"""Turnkey Phase 4 Halo Async-GRPO launcher, topology validator, and 3-seed report merger."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from competition.temp_alloc.halo_env import dataset_builder

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("competition/temp_alloc/configs/async_grpo_temp_controller.yaml")
DEFAULT_POLICY_VLLM_URL = "http://127.0.0.1:8000"
DEFAULT_VLM_BASE_URL = "http://127.0.0.1:8001/v1"
DEFAULT_SEEDS_STR = "0,1,2"
DEFAULT_VLM_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
DEFAULT_POLICY_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
QWEN3_VL_PIXEL_BUDGET = 589824
OOD_TRANSFER_EXPECTED_COUNT = 40
KUBRICOUNT_EXPECTED_COUNT = 50

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


@dataclass(frozen=True)
class ParsedEndpoint:
    """Normalized HTTP endpoint for port/host collision checks."""

    raw_url: str
    scheme: str
    host: str
    canonical_host: str
    port: int


@dataclass(frozen=True)
class TopologyValidation:
    """Validated GPU and HTTP server topology for Phase 4 Halo Async-GRPO."""

    policy_endpoint: ParsedEndpoint
    vlm_endpoint: ParsedEndpoint
    policy_gpus: tuple[str, ...]
    vlm_gpus: tuple[str, ...]
    trainer_gpus: tuple[str, ...]


def normalize_v1_url(url: str) -> str:
    """Ensure an OpenAI-compatible base URL ends with ``/v1``."""
    stripped = url.strip().rstrip("/")
    return stripped if stripped.endswith("/v1") else f"{stripped}/v1"


def normalize_rollout_url(url: str) -> str:
    """Strip a trailing ``/v1`` from a Halo rollout server URL."""
    stripped = url.strip().rstrip("/")
    if stripped.endswith("/v1"):
        return stripped[: -len("/v1")]
    return stripped


def parse_endpoint(url: str, *, label: str) -> ParsedEndpoint:
    """Parse and validate an HTTP/HTTPS server URL."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"{label} must use http:// or https:// scheme, got {url!r}")
    if not parsed.hostname:
        raise ValueError(f"{label} is missing a hostname: {url!r}")
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    if not (1 <= port <= 65535):
        raise ValueError(f"{label} port must be in [1, 65535], got {port}")
    host_lower = parsed.hostname.lower()
    canonical_host = "localhost" if host_lower in _LOCAL_HOSTS else host_lower
    return ParsedEndpoint(
        raw_url=url.strip(),
        scheme=parsed.scheme,
        host=parsed.hostname,
        canonical_host=canonical_host,
        port=port,
    )


def parse_gpu_ids(spec: str | None, *, role: str) -> tuple[str, ...]:
    """Parse a comma-separated ``CUDA_VISIBLE_DEVICES`` string and reject duplicates or blanks."""
    if spec is None:
        return ()
    raw_tokens = [tok.strip() for tok in spec.split(",")]
    if not raw_tokens or any(not tok for tok in raw_tokens):
        raise ValueError(f"Invalid GPU specification for {role}: {spec!r}")
    seen: set[str] = set()
    normalized: list[str] = []
    for tok in raw_tokens:
        if tok.startswith("-") and tok[1:].isdigit():
            raise ValueError(f"Negative GPU index in {role}: {tok!r}")
        if tok in seen:
            raise ValueError(f"Duplicate GPU ID {tok!r} in {role}: {spec!r}")
        seen.add(tok)
        normalized.append(tok)
    return tuple(normalized)


def parse_seeds(seeds_str: str) -> tuple[int, ...]:
    """Parse a comma-separated list of integer evaluation seeds."""
    tokens = [tok.strip() for tok in seeds_str.split(",") if tok.strip()]
    if not tokens:
        raise ValueError(f"--seeds must specify at least one integer seed, got {seeds_str!r}")
    seeds: list[int] = []
    for tok in tokens:
        try:
            seed_val = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid integer seed {tok!r} in --seeds={seeds_str!r}") from exc
        if seed_val in seeds:
            raise ValueError(f"Duplicate seed {seed_val} in --seeds={seeds_str!r}")
        seeds.append(seed_val)
    return tuple(seeds)


def validate_topology(
    *,
    policy_vllm_url: str,
    vlm_base_url: str,
    cuda_policy_gpus: str | None = None,
    cuda_vlm_gpu: str | None = None,
    cuda_trainer_gpus: str | None = None,
    allow_colocated_vlm_policy: bool = False,
) -> TopologyValidation:
    """Validate disjoint HTTP ports and CUDA GPU assignments across roles.

    By default, all three roles (``policy``, ``vlm``, ``trainer``) must use disjoint CUDA devices.
    When ``allow_colocated_vlm_policy=True``, HTTP-only ``vlm`` and ``policy`` may share a GPU
    (e.g., on a 2-GPU node), while ``policy``-vs-``trainer`` and ``vlm``-vs-``trainer`` overlaps
    remain forbidden so NCCL weight synchronization always has distinct devices.
    """
    policy_ep = parse_endpoint(policy_vllm_url, label="--policy-vllm-url")
    vlm_ep = parse_endpoint(vlm_base_url, label="--vlm-base-url")

    if policy_ep.canonical_host == vlm_ep.canonical_host and policy_ep.port == vlm_ep.port:
        raise ValueError(
            f"Port collision: --policy-vllm-url ({policy_vllm_url}) and --vlm-base-url ({vlm_base_url}) "
            f"both target {policy_ep.canonical_host}:{policy_ep.port}"
        )

    policy_gpus = parse_gpu_ids(cuda_policy_gpus, role="--cuda-policy-gpus")
    vlm_gpus = parse_gpu_ids(cuda_vlm_gpu, role="--cuda-vlm-gpu")
    trainer_gpus = parse_gpu_ids(cuda_trainer_gpus, role="--cuda-trainer-gpus")

    role_sets: list[tuple[str, set[str]]] = [
        ("policy", set(policy_gpus)),
        ("vlm", set(vlm_gpus)),
        ("trainer", set(trainer_gpus)),
    ]
    for i in range(len(role_sets)):
        role_a, set_a = role_sets[i]
        if not set_a:
            continue
        for j in range(i + 1, len(role_sets)):
            role_b, set_b = role_sets[j]
            if not set_b:
                continue
            if allow_colocated_vlm_policy and {role_a, role_b} == {"policy", "vlm"}:
                continue
            overlap = sorted(set_a & set_b)
            if overlap:
                raise ValueError(f"Overlapping CUDA_VISIBLE_DEVICES between {role_a} and {role_b}: {overlap}")

    return TopologyValidation(
        policy_endpoint=policy_ep,
        vlm_endpoint=vlm_ep,
        policy_gpus=policy_gpus,
        vlm_gpus=vlm_gpus,
        trainer_gpus=trainer_gpus,
    )


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load the Halo Async-GRPO YAML config file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Halo config not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(data).__name__}")
    return data


def _resolve_transfer_image_path(dataset_dir: Path, raw_image_path: str) -> str:
    """Resolve an image path for transfer eval JSONL without altering existing absolute files."""
    raw = str(raw_image_path).strip()
    if not raw:
        raise ValueError(f"Empty image_path in manifest under {dataset_dir}")
    path = Path(raw)
    if path.is_absolute():
        if path.is_file():
            return str(path)
        fallback = dataset_dir / "images" / path.name
        if fallback.is_file():
            return str(fallback.resolve())
        return str(path)
    return str((dataset_dir.resolve() / path).resolve())


def _write_transfer_eval_jsonl(
    *,
    manifest_path: Path,
    dataset_root: Path,
    split_name: str,
    output_path: Path,
    fallback_count: float,
    t_cap: float,
    max_turns: int,
    expected_count: int | None = None,
    strict_counts: bool = False,
) -> tuple[Path | None, int]:
    """Build a text-only Halo eval JSONL for a transfer split (e.g. ood_transfer or kubricount_transfer)."""
    all_rows = dataset_builder.load_manifest_rows(manifest_path)
    split_rows = [row for row in all_rows if row.get("split") == split_name]
    if strict_counts and expected_count is not None and len(split_rows) != expected_count:
        raise ValueError(
            f"Transfer split {split_name!r} count mismatch in {manifest_path}: "
            f"got {len(split_rows)}, expected {expected_count}"
        )
    if not split_rows:
        return None, 0

    if split_name == "kubricount_transfer":
        for row in split_rows:
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError("KubriCount transfer requires each source manifest row's counting prompt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in split_rows:
            scene_id = str(row["scene_id"]).strip()
            raw_count = row.get("true_count")
            if raw_count is None:
                raw_count = row.get("retained_count")
            if raw_count is None or isinstance(raw_count, bool) or int(raw_count) < 1:
                raise ValueError(f"Invalid true_count={raw_count!r} for {split_name} scene {scene_id!r}")
            record = {
                "prompt": dataset_builder.format_controller_prompt(
                    scene_id,
                    max_turns=max_turns,
                    t_cap=t_cap,
                    counting_task="objects" if split_name == "kubricount_transfer" else "jelly_beans",
                ),
                "answer": str(int(raw_count)),
                "scene_id": scene_id,
                "image_path": _resolve_transfer_image_path(dataset_root, str(row["image_path"])),
                "fallback_count": float(fallback_count),
            }
            if split_name == "kubricount_transfer":
                record.update(
                    counting_task="objects",
                    vlm_prompt=row["prompt"],
                    split=split_name,
                    fallback_source="frozen_dev_pilot",
                )
            handle.write(json.dumps(record) + "\n")
    return output_path, len(split_rows)


def build_phase4_datasets(
    *,
    benchmark_dir: Path,
    kubricount_dir: Path | None,
    datasets_dir: Path,
    t_cap: float,
    max_turns: int,
    allow_partial: bool,
) -> tuple[dict[str, Path], float]:
    """Build ``halo_train``, ``dev_val``, ``confirmatory``, ``ood_transfer``, and optional ``kubricount_transfer`` JSONLs."""
    strict_counts = not allow_partial
    bench_manifest = benchmark_dir / "private_scene_manifest.jsonl"
    bench_root = benchmark_dir.resolve()
    summary = dataset_builder.build_halo_datasets(
        manifest_path=bench_manifest,
        output_dir=datasets_dir,
        t_cap=t_cap,
        max_turns=max_turns,
        source_image_root=bench_root,
        target_image_root=bench_root,
        strict_counts=strict_counts,
    )
    paths: dict[str, Path] = dict(summary.output_paths)

    ood_path, _ = _write_transfer_eval_jsonl(
        manifest_path=bench_manifest,
        dataset_root=bench_root,
        split_name="ood_transfer",
        output_path=datasets_dir / "ood_transfer.jsonl",
        fallback_count=summary.fallback_count,
        t_cap=t_cap,
        max_turns=max_turns,
        expected_count=OOD_TRANSFER_EXPECTED_COUNT,
        strict_counts=strict_counts,
    )
    if ood_path is not None:
        paths["ood_transfer"] = ood_path

    if kubricount_dir is not None:
        kubri_manifest = kubricount_dir / "private_scene_manifest.jsonl"
        kubri_path, _ = _write_transfer_eval_jsonl(
            manifest_path=kubri_manifest,
            dataset_root=kubricount_dir.resolve(),
            split_name="kubricount_transfer",
            output_path=datasets_dir / "kubricount_transfer.jsonl",
            fallback_count=summary.fallback_count,
            t_cap=t_cap,
            max_turns=max_turns,
            expected_count=KUBRICOUNT_EXPECTED_COUNT,
            strict_counts=strict_counts,
        )
        if kubri_path is not None:
            paths["kubricount_transfer"] = kubri_path

    return paths, summary.fallback_count


def _format_env_cmd(env_prefix: Mapping[str, str], cmd: Sequence[str]) -> str:
    """Format a shell command prefixed with explicit environment variable assignments."""
    parts = [f"{k}={shlex.quote(v)}" for k, v in env_prefix.items()]
    parts.append(shlex.join(cmd))
    return " ".join(parts)


def _pick_display_gpus(
    explicit: tuple[str, ...],
    count: int,
    used: set[str],
) -> tuple[str, ...]:
    """Return explicit GPU IDs or pick disjoint default GPU indices for dry-run display."""
    if explicit:
        return explicit
    picked: list[str] = []
    idx = 0
    while len(picked) < count:
        cand = str(idx)
        if cand not in used:
            picked.append(cand)
            used.add(cand)
        idx += 1
    return tuple(picked)


def build_launch_plan(
    *,
    benchmark_dir: Path,
    kubricount_dir: Path | None,
    output_dir: Path,
    config_path: Path,
    config_data: Mapping[str, Any],
    topology: TopologyValidation,
    seeds: Sequence[int],
    eval_only: bool,
    policy_model_path: str | None,
    allow_partial: bool,
    vlm_model_override: str | None = None,
) -> dict[str, Any]:
    """Build exact runnable multi-GPU launch commands for policy vLLM, frozen VLM, training, and evaluation."""
    env_kwargs = dict(config_data.get("environment_kwargs") or {})
    policy_model = policy_model_path or str(config_data.get("model_name_or_path") or DEFAULT_POLICY_MODEL)
    vlm_model = vlm_model_override or str(env_kwargs.get("vlm_model") or DEFAULT_VLM_MODEL)
    t_cap = float(env_kwargs.get("t_cap", 1.3))
    max_turns = int(config_data.get("max_turns", 5))
    reward_scale = float(env_kwargs.get("reward_scale", 0.08))

    claimed = set(topology.policy_gpus) | set(topology.vlm_gpus) | set(topology.trainer_gpus)
    policy_gpus = _pick_display_gpus(topology.policy_gpus, 1, claimed)
    vlm_gpus = _pick_display_gpus(topology.vlm_gpus, 1, claimed)
    trainer_gpus = _pick_display_gpus(topology.trainer_gpus, 2, claimed)

    policy_vllm_cmd = [
        "vllm",
        "serve",
        policy_model,
        "--host",
        topology.policy_endpoint.host,
        "--port",
        str(topology.policy_endpoint.port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(len(policy_gpus)),
        "--weight-transfer-config",
        json.dumps({"backend": "nccl"}),
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
    ]
    policy_vllm_env = {
        "CUDA_VISIBLE_DEVICES": ",".join(policy_gpus),
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }

    frozen_vlm_cmd = [
        "vllm",
        "serve",
        vlm_model,
        "--host",
        topology.vlm_endpoint.host,
        "--port",
        str(topology.vlm_endpoint.port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(len(vlm_gpus)),
        "--max-model-len",
        "4096",
        "--limit-mm-per-prompt",
        json.dumps({"image": 1, "video": 0}),
        "--mm-processor-kwargs",
        json.dumps({"min_pixels": QWEN3_VL_PIXEL_BUDGET, "max_pixels": QWEN3_VL_PIXEL_BUDGET}),
        "--generation-config",
        "vllm",
        "--enable-prefix-caching",
    ]
    frozen_vlm_env = {
        "CUDA_VISIBLE_DEVICES": ",".join(vlm_gpus),
        "VLLM_SERVER_DEV_MODE": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }

    datasets_dir = output_dir / "datasets"
    dataset_builder_cmd = [
        sys.executable,
        "-m",
        "competition.temp_alloc.halo_env.dataset_builder",
        "--manifest",
        str(benchmark_dir / "private_scene_manifest.jsonl"),
        "--output-dir",
        str(datasets_dir),
        "--t-cap",
        str(t_cap),
        "--max-turns",
        str(max_turns),
        "--source-image-root",
        str(benchmark_dir.resolve()),
        "--target-image-root",
        str(benchmark_dir.resolve()),
    ]
    if not allow_partial:
        dataset_builder_cmd.append("--strict-counts")

    resolved_config_path = output_dir / "resolved_async_grpo_config.yaml"
    checkpoints_dir = output_dir / "checkpoints" / "async-grpo-temp-controller"
    train_cmd = [
        "torchrun",
        f"--nproc_per_node={len(trainer_gpus)}",
        "competition/temp_alloc/halo_env/train_controller.py",
        str(resolved_config_path),
    ]
    train_display_env = {
        "CUDA_VISIBLE_DEVICES": ",".join(trainer_gpus),
    }
    train_live_env = {"CUDA_VISIBLE_DEVICES": ",".join(topology.trainer_gpus)} if topology.trainer_gpus else {}

    eval_splits = ["confirmatory", "ood_transfer"]
    if kubricount_dir is not None:
        eval_splits.append("kubricount_transfer")

    vlm_v1_url = normalize_v1_url(topology.vlm_endpoint.raw_url)
    policy_v1_url = normalize_v1_url(topology.policy_endpoint.raw_url)
    eval_commands: dict[str, list[str]] = {}
    for split_name in eval_splits:
        eval_commands[split_name] = [
            sys.executable,
            "-m",
            "competition.temp_alloc.halo_env.eval_controller",
            "--dataset",
            str(datasets_dir / f"{split_name}.jsonl"),
            "--controller-url",
            policy_v1_url,
            "--controller-model",
            policy_model,
            "--vlm-url",
            vlm_v1_url,
            "--vlm-model",
            vlm_model,
            "--output-dir",
            str(output_dir / "eval" / split_name),
            "--seeds",
            *[str(s) for s in seeds],
            "--split-name",
            split_name,
            "--t-cap",
            str(t_cap),
            "--max-turns",
            str(max_turns),
            "--reward-scale",
            str(reward_scale),
        ]

    return {
        "config_path": str(config_path),
        "resolved_config_path": str(resolved_config_path),
        "checkpoints_dir": str(checkpoints_dir),
        "datasets_dir": str(datasets_dir),
        "policy_model": policy_model,
        "vlm_model": vlm_model,
        "t_cap": t_cap,
        "max_turns": max_turns,
        "reward_scale": reward_scale,
        "seeds": list(seeds),
        "eval_only": eval_only,
        "allow_partial": allow_partial,
        "policy_vllm_cmd": _format_env_cmd(policy_vllm_env, policy_vllm_cmd),
        "frozen_vlm_cmd": _format_env_cmd(frozen_vlm_env, frozen_vlm_cmd),
        "dataset_builder_cmd": shlex.join(dataset_builder_cmd),
        "train_cmd": None if eval_only else _format_env_cmd(train_display_env, train_cmd),
        "train_argv": None if eval_only else train_cmd,
        "train_env": train_live_env,
        "eval_commands": {k: shlex.join(v) for k, v in eval_commands.items()},
        "eval_argvs": eval_commands,
    }


def _write_resolved_training_config(
    *,
    base_config: Mapping[str, Any],
    output_path: Path,
    train_dataset_path: Path,
    rollout_server_url: str,
    vlm_base_url: str,
    vlm_model: str,
    checkpoints_dir: Path,
    policy_model_path: str | None,
) -> Path:
    """Write a resolved Halo Async-GRPO YAML config without mutating the repository template."""
    resolved = copy.deepcopy(dict(base_config))
    resolved["dataset"] = [str(train_dataset_path)]
    resolved["rollout_server_url"] = normalize_rollout_url(rollout_server_url)
    resolved["output_dir"] = str(checkpoints_dir)
    if policy_model_path is not None:
        resolved["model_name_or_path"] = policy_model_path
    env_kwargs = dict(resolved.get("environment_kwargs") or {})
    env_kwargs["vlm_base_url"] = normalize_v1_url(vlm_base_url)
    env_kwargs["vlm_model"] = vlm_model
    resolved["environment_kwargs"] = env_kwargs

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    return output_path


def run_subprocess(cmd: Sequence[str], *, env_overrides: Mapping[str, str] | None = None) -> None:
    """Run an external command, propagating environment overrides and raising on failure."""
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    logger.info("Executing command: %s", shlex.join(cmd))
    subprocess.run(list(cmd), env=env, check=True)


def run_eval_split(
    *,
    split_name: str,
    eval_argv: Sequence[str],
    eval_output_dir: Path,
) -> dict[str, Any]:
    """Invoke ``eval_controller.py`` for one split and return its parsed ``summary.json``."""
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    run_subprocess(eval_argv)
    summary_path = eval_output_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"eval_controller for split {split_name!r} did not produce {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def extract_training_curve(checkpoints_dir: Path) -> tuple[list[int], list[float]]:
    """Extract real ``(step, reward)`` pairs from Halo ``trainer_state.json`` if present."""
    candidates: list[Path] = []
    root_state = checkpoints_dir / "trainer_state.json"
    if root_state.is_file():
        candidates.append(root_state)
    if checkpoints_dir.is_dir():
        ckpt_states = sorted(
            checkpoints_dir.glob("checkpoint-*/trainer_state.json"),
            key=lambda p: int(p.parent.name.split("-")[-1]) if p.parent.name.split("-")[-1].isdigit() else -1,
            reverse=True,
        )
        candidates.extend(ckpt_states)

    if not candidates:
        return [], []

    state = json.loads(candidates[0].read_text(encoding="utf-8"))
    history = state.get("log_history")
    if not isinstance(history, list):
        return [], []

    steps: list[int] = []
    rewards: list[float] = []
    for entry in history:
        if not isinstance(entry, Mapping):
            continue
        step = entry.get("step")
        if step is None or isinstance(step, bool):
            continue
        reward_val = None
        for key in ("reward", "rewards/mean", "train/reward", "reward/objective"):
            cand = entry.get(key)
            if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(cand):
                reward_val = float(cand)
                break
        if reward_val is not None:
            steps.append(int(step))
            rewards.append(reward_val)
    return steps, rewards


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def merge_phase4_into_bundle(
    *,
    phase3_bundle_path: Path,
    halo_eval: Mapping[str, Any],
    output_dir: Path,
    checkpoints_dir: Path | None = None,
    base_eval_summary: Mapping[str, Any] | None = None,
) -> tuple[Path, dict[str, Path]]:
    """Merge measured Phase 4 ``halo_eval`` into a copy of ``results_bundle.json`` and render reports."""
    if not phase3_bundle_path.is_file():
        raise FileNotFoundError(f"Phase 3 results bundle not found: {phase3_bundle_path}")

    original = json.loads(phase3_bundle_path.read_text(encoding="utf-8"))
    if not isinstance(original, dict):
        raise ValueError(f"Expected JSON object in {phase3_bundle_path}, got {type(original).__name__}")

    merged = copy.deepcopy(original)
    merged["halo_eval"] = copy.deepcopy(dict(halo_eval))
    if isinstance(merged.get("metadata"), dict):
        merged["metadata"]["halo_eval_status"] = "completed"

    existing_hc = merged.get("halo_controller")
    existing_hc_dict = dict(existing_hc) if isinstance(existing_hc, Mapping) else {}

    train_steps: list[int] = []
    train_rewards: list[float] = []
    if checkpoints_dir is not None:
        train_steps, train_rewards = extract_training_curve(checkpoints_dir)
    if not train_steps and isinstance(existing_hc_dict.get("train_steps"), list):
        train_steps = list(existing_hc_dict["train_steps"])
        train_rewards = list(existing_hc_dict.get("train_rewards") or [])

    # Build seed_evals ONLY when both real base_sle and real trained_sle exist; never fabricate values.
    base_sle_by_seed: dict[int, float] = {}
    if base_eval_summary is not None:
        per_seed_base = base_eval_summary.get("per_seed") or {}
        if isinstance(per_seed_base, Mapping):
            for seed_key, metrics in per_seed_base.items():
                if isinstance(metrics, Mapping):
                    val = _finite_float(metrics.get("mse_log10"))
                    if val is not None:
                        base_sle_by_seed[int(seed_key)] = val
    elif isinstance(existing_hc_dict.get("seed_evals"), list):
        for item in existing_hc_dict["seed_evals"]:
            if isinstance(item, Mapping) and "seed" in item:
                val = _finite_float(item.get("base_sle"))
                if val is not None:
                    base_sle_by_seed[int(item["seed"])] = val

    splits_payload = halo_eval.get("splits") or {}
    conf_eval = splits_payload.get("confirmatory") if isinstance(splits_payload, Mapping) else None
    seed_evals: list[dict[str, Any]] = []
    if isinstance(conf_eval, Mapping):
        per_seed_trained = conf_eval.get("per_seed") or {}
        if isinstance(per_seed_trained, Mapping):
            for seed_key in sorted(per_seed_trained.keys(), key=int):
                seed_int = int(seed_key)
                metrics = per_seed_trained[seed_key]
                trained_val = _finite_float(metrics.get("mse_log10")) if isinstance(metrics, Mapping) else None
                base_val = base_sle_by_seed.get(seed_int)
                if trained_val is not None and base_val is not None:
                    seed_evals.append(
                        {
                            "seed": seed_int,
                            "base_sle": base_val,
                            "trained_sle": trained_val,
                        }
                    )

    merged["halo_controller"] = {
        "controller_model": halo_eval.get("controller_model"),
        "vlm_model": halo_eval.get("vlm_model"),
        "seeds": list(halo_eval.get("seeds") or []),
        "train_steps": train_steps,
        "train_rewards": train_rewards,
        "seed_evals": seed_evals,
        "splits": copy.deepcopy(dict(splits_payload)) if isinstance(splits_payload, Mapping) else {},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_bundle_path = output_dir / "results_bundle.json"
    merged_bundle_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    from competition.temp_alloc.analysis.report import write_report_bundle  # noqa: PLC0415

    written_reports = write_report_bundle(merged, output_dir)
    return merged_bundle_path, written_reports


def format_dry_run_output(plan: Mapping[str, Any]) -> str:
    """Render exact runnable multi-GPU launch commands for operator inspection."""
    lines = [
        "=== Phase 4 Halo Async-GRPO Launch Plan (dry-run) ===",
        f"Policy model:  {plan['policy_model']}",
        f"Frozen VLM:    {plan['vlm_model']}",
        f"Seeds:         {plan['seeds']}",
        f"Eval only:     {plan['eval_only']}",
        f"Allow partial: {plan['allow_partial']}",
        "",
        "[1] Launch Policy vLLM Server (Async-GRPO Rollout + Weight Sync):",
        f"  {plan['policy_vllm_cmd']}",
        "",
        "[2] Launch Frozen VLM vLLM Server (768x768 Pinned Processor):",
        f"  {plan['frozen_vlm_cmd']}",
        "",
        "[3] Build Halo Text-Only JSONL Datasets:",
        f"  {plan['dataset_builder_cmd']}",
        "",
    ]
    if plan["train_cmd"] is not None:
        lines.extend(
            [
                "[4] Train Halo Async-GRPO Controller:",
                f"  {plan['train_cmd']}",
                "",
            ]
        )
    else:
        lines.extend(["[4] Training skipped (--eval-only)", ""])

    lines.append("[5] Evaluate Controller Across Seeds:")
    for split_name, cmd_str in plan["eval_commands"].items():
        lines.append(f"  # {split_name}")
        lines.append(f"  {cmd_str}")
    return "\n".join(lines) + "\n"


def run_phase4(
    *,
    benchmark_dir: Path,
    kubricount_dir: Path | None,
    phase3_bundle: Path | None,
    output_dir: Path,
    config: Path,
    policy_vllm_url: str,
    vlm_base_url: str,
    seeds_str: str,
    dry_run: bool,
    eval_only: bool,
    policy_model_path: str | None,
    allow_partial: bool,
    cuda_policy_gpus: str | None,
    cuda_vlm_gpu: str | None,
    cuda_trainer_gpus: str | None,
    base_eval_summary_path: Path | None = None,
    vlm_model_override: str | None = None,
    allow_colocated_vlm_policy: bool = False,
) -> dict[str, Any]:
    """Orchestrate topology validation, dataset build, Halo training, 3-seed eval, and bundle merge."""
    seeds = parse_seeds(seeds_str)
    topology = validate_topology(
        policy_vllm_url=policy_vllm_url,
        vlm_base_url=vlm_base_url,
        cuda_policy_gpus=cuda_policy_gpus,
        cuda_vlm_gpu=cuda_vlm_gpu,
        cuda_trainer_gpus=cuda_trainer_gpus,
        allow_colocated_vlm_policy=allow_colocated_vlm_policy,
    )
    config_data = load_yaml_config(config)

    plan = build_launch_plan(
        benchmark_dir=benchmark_dir,
        kubricount_dir=kubricount_dir,
        output_dir=output_dir,
        config_path=config,
        config_data=config_data,
        topology=topology,
        seeds=seeds,
        eval_only=eval_only,
        policy_model_path=policy_model_path,
        allow_partial=allow_partial,
        vlm_model_override=vlm_model_override,
    )

    if dry_run:
        sys.stdout.write(format_dry_run_output(plan))
        return {"dry_run": True, "plan": plan}

    datasets_dir = Path(plan["datasets_dir"])
    dataset_paths, fallback_count = build_phase4_datasets(
        benchmark_dir=benchmark_dir,
        kubricount_dir=kubricount_dir,
        datasets_dir=datasets_dir,
        t_cap=float(plan["t_cap"]),
        max_turns=int(plan["max_turns"]),
        allow_partial=allow_partial,
    )

    checkpoints_dir = Path(plan["checkpoints_dir"])
    if not eval_only:
        resolved_cfg_path = _write_resolved_training_config(
            base_config=config_data,
            output_path=Path(plan["resolved_config_path"]),
            train_dataset_path=dataset_paths["halo_train"],
            rollout_server_url=policy_vllm_url,
            vlm_base_url=vlm_base_url,
            vlm_model=str(plan["vlm_model"]),
            checkpoints_dir=checkpoints_dir,
            policy_model_path=policy_model_path,
        )
        logger.info("Wrote resolved Halo config to %s", resolved_cfg_path)
        run_subprocess(plan["train_argv"], env_overrides=plan["train_env"])

    split_summaries: dict[str, Any] = {}
    for split_name, eval_argv in plan["eval_argvs"].items():
        if split_name not in dataset_paths:
            logger.warning("Skipping split %s: dataset file was not generated", split_name)
            continue
        eval_out_dir = output_dir / "eval" / split_name
        split_summaries[split_name] = run_eval_split(
            split_name=split_name,
            eval_argv=eval_argv,
            eval_output_dir=eval_out_dir,
        )

    base_eval_summary: dict[str, Any] | None = None
    if base_eval_summary_path is not None:
        base_eval_summary = json.loads(base_eval_summary_path.read_text(encoding="utf-8"))

    halo_eval: dict[str, Any] = {
        "controller_model": plan["policy_model"],
        "policy_vllm_url": normalize_v1_url(policy_vllm_url),
        "vlm_base_url": normalize_v1_url(vlm_base_url),
        "vlm_model": plan["vlm_model"],
        "seeds": list(seeds),
        "fallback_count": fallback_count,
        "eval_only": eval_only,
        "splits": split_summaries,
    }
    if base_eval_summary is not None:
        halo_eval["base_confirmatory"] = base_eval_summary

    output_dir.mkdir(parents=True, exist_ok=True)
    halo_eval_path = output_dir / "halo_eval_summary.json"
    halo_eval_path.write_text(json.dumps(halo_eval, indent=2) + "\n", encoding="utf-8")

    result: dict[str, Any] = {
        "dry_run": False,
        "datasets": {k: str(v) for k, v in dataset_paths.items()},
        "halo_eval_path": str(halo_eval_path),
        "halo_eval": halo_eval,
    }

    if phase3_bundle is not None:
        merged_path, written_reports = merge_phase4_into_bundle(
            phase3_bundle_path=phase3_bundle,
            halo_eval=halo_eval,
            output_dir=output_dir,
            checkpoints_dir=checkpoints_dir if checkpoints_dir.exists() else None,
            base_eval_summary=base_eval_summary,
        )
        result["merged_bundle_path"] = str(merged_path)
        result["report_artifacts"] = {k: str(v) for k, v in written_reports.items()}

    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Phase 4 Halo Async-GRPO launcher."""
    parser = argparse.ArgumentParser(description="Turnkey Phase 4 Halo Async-GRPO launcher and 3-seed evaluator.")
    parser.add_argument("--benchmark-dir", type=Path, required=True, help="Path to rendered jar benchmark dir.")
    parser.add_argument("--kubricount-dir", type=Path, default=None, help="Optional KubriCount transfer dir.")
    parser.add_argument(
        "--phase3-bundle",
        type=Path,
        default=None,
        help="Optional Phase 3 results_bundle.json to copy, merge with halo_eval, and re-render reports.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for Phase 4 artifacts.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to Halo Async-GRPO YAML config.",
    )
    parser.add_argument(
        "--policy-vllm-url",
        type=str,
        default=DEFAULT_POLICY_VLLM_URL,
        help="Policy vLLM OpenAI/rollout server URL.",
    )
    parser.add_argument(
        "--vlm-base-url",
        type=str,
        default=DEFAULT_VLM_BASE_URL,
        help="Frozen VLM OpenAI-compatible server base URL.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=DEFAULT_SEEDS_STR,
        help="Comma-separated evaluation seeds (default: 0,1,2).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate topology and print exact runnable multi-GPU launch commands without running.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip Halo training and only run 3-seed evaluation and optional bundle merge.",
    )
    parser.add_argument(
        "--policy-model-path",
        type=str,
        default=None,
        help="Override controller model path or served model ID.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow non-spec split counts when building Halo JSONL datasets.",
    )
    parser.add_argument(
        "--cuda-policy-gpus",
        type=str,
        default=None,
        help="Comma-separated CUDA GPU IDs assigned to policy vLLM server.",
    )
    parser.add_argument(
        "--cuda-vlm-gpu",
        type=str,
        default=None,
        help="Comma-separated CUDA GPU ID(s) assigned to frozen VLM server.",
    )
    parser.add_argument(
        "--cuda-trainer-gpus",
        type=str,
        default=None,
        help="Comma-separated CUDA GPU IDs assigned to Halo Async-GRPO trainer.",
    )
    parser.add_argument(
        "--base-eval-summary",
        type=Path,
        default=None,
        help="Optional precomputed base controller summary.json for confirmatory base-vs-trained curves.",
    )
    parser.add_argument(
        "--vlm-model",
        type=str,
        default=None,
        help="Optional override for frozen VLM served model ID.",
    )
    parser.add_argument(
        "--allow-colocated-vlm-policy",
        action="store_true",
        help="Permit HTTP-only frozen VLM and policy vLLM to share a GPU while keeping trainer GPUs disjoint.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Phase 4 Halo Async-GRPO orchestration."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    run_phase4(
        benchmark_dir=args.benchmark_dir,
        kubricount_dir=args.kubricount_dir,
        phase3_bundle=args.phase3_bundle,
        output_dir=args.output_dir,
        config=args.config,
        policy_vllm_url=args.policy_vllm_url,
        vlm_base_url=args.vlm_base_url,
        seeds_str=args.seeds,
        dry_run=args.dry_run,
        eval_only=args.eval_only,
        policy_model_path=args.policy_model_path,
        allow_partial=args.allow_partial,
        cuda_policy_gpus=args.cuda_policy_gpus,
        cuda_vlm_gpu=args.cuda_vlm_gpu,
        cuda_trainer_gpus=args.cuda_trainer_gpus,
        base_eval_summary_path=args.base_eval_summary,
        vlm_model_override=args.vlm_model,
        allow_colocated_vlm_policy=args.allow_colocated_vlm_policy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
