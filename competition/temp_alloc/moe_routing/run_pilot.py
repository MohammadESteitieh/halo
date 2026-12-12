"""Turnkey Stage 0 Go/No-Go pilot runner for MoE expert routing perturbation.

Runs all arms (1x_greedy, 5x_temp_0.7, persistent Gaussian router bias sweep, and persistent
expert dropout control) through the exact same HF BF16 model and fixed volumetric_cot prompt.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import tarfile
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from competition.temp_alloc.halo_env.orchestrator_env import (
        build_strategy_vlm_prompt,
        parse_vlm_response,
    )
except ImportError:
    # Standalone fallback (exact match to orchestrator_env.py) when running outside Halo runtime.
    _FINAL_LINE_RE = re.compile(r"^FINAL_COUNT:\s*([0-9]+)$")
    _RELAXED_INT_RE = re.compile(r"\b([0-9]+)\b")

    @dataclass(frozen=True)
    class ParsedVLMResponse:  # type: ignore[no-redef]
        guess: int | None
        valid: bool
        failure_reason: str | None = None
        relaxed_guess: int | None = None

    def build_strategy_vlm_prompt(  # type: ignore[misc]
        *,
        strategy: str,
        domain: str,
        target_description: str,
        prior_valid_guesses: Sequence[int] = (),
    ) -> tuple[str, str, int]:
        del prior_valid_guesses
        desc = target_description.strip() or "items in this scene"
        if strategy != "volumetric_cot":
            raise ValueError(f"Standalone fallback only supports strategy='volumetric_cot', got {strategy!r}")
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
        return "full", "\n".join(lines), 640

    def parse_vlm_response(  # type: ignore[misc]
        raw_text: str | None,
        finish_reason: str | None,
        *,
        strategy: str,
        completion_tokens: int | None = None,
        max_tokens: int,
        allow_zero: bool = False,
    ) -> ParsedVLMResponse:
        del strategy
        min_val = 0 if allow_zero else 1
        trimmed = (raw_text or "").strip()
        relaxed: int | None = None
        if trimmed:
            all_ints = _RELAXED_INT_RE.findall(trimmed)
            if all_ints:
                cand = int(all_ints[-1])
                if cand >= min_val:
                    relaxed = cand
        if finish_reason == "length":
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="truncated", relaxed_guess=relaxed)
        if completion_tokens is not None and completion_tokens >= max_tokens and finish_reason != "stop":
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="truncated", relaxed_guess=relaxed)
        if finish_reason is not None and finish_reason != "stop":
            return ParsedVLMResponse(
                guess=None, valid=False, failure_reason=f"finish_reason_{finish_reason}", relaxed_guess=relaxed
            )
        if not trimmed:
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="empty", relaxed_guess=None)
        lines = [ln.strip() for ln in trimmed.splitlines() if ln.strip()]
        if not lines:
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="empty", relaxed_guess=None)
        match = _FINAL_LINE_RE.fullmatch(lines[-1])
        if match is None:
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="non_digit", relaxed_guess=relaxed)
        val = int(match.group(1))
        if val < min_val:
            return ParsedVLMResponse(guess=None, valid=False, failure_reason="non_positive", relaxed_guess=relaxed)
        return ParsedVLMResponse(guess=val, valid=True, failure_reason=None, relaxed_guess=val)


from competition.temp_alloc.moe_routing.analysis import evaluate_pilot_records, render_pilot_markdown
from competition.temp_alloc.moe_routing.router_hook import (
    MoERoutingHookManager,
    RoutingPerturbationConfig,
    compute_agent_layer_seed,
    discover_moe_routers,
)

logger = logging.getLogger(__name__)

DEFAULT_HF_DATASET_URL = (
    "https://huggingface.co/datasets/Riseify/halo-counting-orchestrator-520/resolve/main/phase5_datasets.tar.gz"
)
DEFAULT_MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
DEFAULT_IMAGE_SIZE = 768
DEFAULT_MAX_TOKENS = 384


def _ensure_dataset_extracted(
    *,
    dataset_dir: Path | None,
    dataset_archive: Path | None,
    download_hf_dataset: bool,
    cache_dir: Path,
) -> Path:
    if dataset_dir is not None and dataset_dir.is_dir():
        return dataset_dir
    archive = dataset_archive
    if archive is None:
        if not download_hf_dataset:
            raise ValueError("Pass --dataset-dir, --dataset-archive, or --download-hf-dataset.")
        cache_dir.mkdir(parents=True, exist_ok=True)
        archive = cache_dir / "phase5_datasets.tar.gz"
        if not archive.is_file():
            logger.info("Downloading %s -> %s", DEFAULT_HF_DATASET_URL, archive)
            urllib.request.urlretrieve(DEFAULT_HF_DATASET_URL, archive)  # noqa: S310
    extract_root = cache_dir / "extracted_phase5_datasets"
    marker = extract_root / ".extracted_ok"
    if not marker.is_file():
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(extract_root, filter="data")
        marker.write_text("ok\n", encoding="utf-8")
    return extract_root


def _build_missing_splits_if_raw_archive(dataset_root: Path) -> Path | None:
    """Build Phase 5 split JSONLs if ``dataset_root`` contains extracted raw manifests."""
    required = ("benchmark", "kubri_train", "kubri_dev_val", "kubricount_transfer")
    if not all((dataset_root / name / "private_scene_manifest.jsonl").is_file() for name in required):
        return None
    built_dir = dataset_root / "_built_splits"
    marker = built_dir / ".built_ok"
    if not marker.is_file():
        from competition.temp_alloc.halo_env.orchestrator_dataset import build_orchestrator_datasets  # noqa: PLC0415

        build_orchestrator_datasets(
            benchmark_dir=dataset_root / "benchmark",
            kubri_train_dir=dataset_root / "kubri_train",
            kubri_dev_val_dir=dataset_root / "kubri_dev_val",
            kubricount_transfer_dir=dataset_root / "kubricount_transfer",
            output_dir=built_dir,
            strict_counts=True,
        )
        marker.write_text("ok\n", encoding="utf-8")
    return built_dir


def load_pilot_scenes(dataset_root: Path, split: str, *, smoke_scenes: int | None = None) -> list[dict[str, Any]]:
    """Locate ``<split>.jsonl`` under ``dataset_root`` and resolve image paths."""
    candidates = [p for p in sorted(dataset_root.rglob(f"{split}.jsonl")) if not p.name.startswith("._")]
    if not candidates:
        built_dir = _build_missing_splits_if_raw_archive(dataset_root)
        if built_dir is not None:
            candidates = [p for p in sorted(built_dir.rglob(f"{split}.jsonl")) if not p.name.startswith("._")]
    if not candidates:
        raise FileNotFoundError(f"Could not find {split}.jsonl under {dataset_root}")
    jsonl_path = candidates[0]
    rows: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        raw_img = str(row["image_path"])
        img_path = Path(raw_img)
        if not img_path.is_file():
            rel_candidates = [jsonl_path.parent / raw_img, dataset_root / raw_img]
            found = next((c for c in rel_candidates if c.is_file()), None)
            if found is None and len(img_path.parts) >= 2:
                tail = Path(*img_path.parts[-2:])
                matches = [
                    p
                    for p in sorted(dataset_root.rglob(img_path.name))
                    if not p.name.startswith("._") and Path(*p.parts[-2:]) == tail
                ]
                found = matches[0] if matches else None
            if found is None:
                matches = [p for p in sorted(dataset_root.rglob(img_path.name)) if not p.name.startswith("._")]
                found = matches[0] if matches else None
            if found is None:
                raise FileNotFoundError(f"Image {raw_img!r} not found under {dataset_root}")
            img_path = found
        rows.append(
            {
                "scene_id": str(row["scene_id"]),
                "domain": str(row.get("domain") or ("kubri_2d" if "kubri" in str(row["scene_id"]) else "jar_3d")),
                "true_count": int(float(row.get("true_count", row.get("answer")))),
                "target_description": str(row.get("target_description") or "jelly beans inside the jar"),
                "fallback_count": float(row.get("fallback_count") or 50.0),
                "image_path": str(img_path),
            }
        )

    if smoke_scenes is not None and smoke_scenes < len(rows):
        # Balanced slice across domains
        jars = [r for r in rows if r["domain"] == "jar_3d"]
        kubri = [r for r in rows if r["domain"] != "jar_3d"]
        n_kubri = min(len(kubri), max(1, smoke_scenes // 2))
        n_jars = min(len(jars), smoke_scenes - n_kubri)
        rows = jars[:n_jars] + kubri[:n_kubri]
    return rows


def _build_arm_specs(
    *,
    sigmas: Sequence[float],
    drop_rates: Sequence[float],
    k_agents: int,
    include_full_logit_ablation: bool,
) -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = [
        {
            "arm_id": "1x_greedy",
            "k": 1,
            "temperature": 0.0,
            "mode": "none",
            "sigma": 0.0,
            "drop": 0.0,
            "sel_only": True,
        },
        {
            "arm_id": "5x_temp_0.7",
            "k": k_agents,
            "temperature": 0.7,
            "mode": "none",
            "sigma": 0.0,
            "drop": 0.0,
            "sel_only": True,
        },
    ]
    for sigma in sigmas:
        arms.append(
            {
                "arm_id": f"route_sigma_{sigma:.2f}",
                "k": k_agents,
                "temperature": 0.0,
                "mode": "gaussian_bias",
                "sigma": float(sigma),
                "drop": 0.0,
                "sel_only": True,
            }
        )
    if include_full_logit_ablation and sigmas:
        mid = float(sigmas[len(sigmas) // 2])
        arms.append(
            {
                "arm_id": f"route_sigma_{mid:.2f}_full_logit",
                "k": k_agents,
                "temperature": 0.0,
                "mode": "gaussian_bias",
                "sigma": mid,
                "drop": 0.0,
                "sel_only": False,
            }
        )
    for drop_p in drop_rates:
        arms.append(
            {
                "arm_id": f"drop_p_{drop_p:.2f}",
                "k": k_agents,
                "temperature": 0.0,
                "mode": "expert_dropout",
                "sigma": 0.0,
                "drop": float(drop_p),
                "sel_only": True,
            }
        )
    return arms


def _load_existing_keys(records_path: Path) -> tuple[list[dict[str, Any]], set[tuple[str, str, int]]]:
    records: list[dict[str, Any]] = []
    done: set[tuple[str, str, int]] = set()
    if not records_path.is_file():
        return records, done
    for line in records_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        records.append(rec)
        done.add((str(rec["arm_id"]), str(rec["scene_id"]), int(rec["agent_idx"])))
    return records, done


def run_pilot(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_root = _ensure_dataset_extracted(
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        dataset_archive=Path(args.dataset_archive) if args.dataset_archive else None,
        download_hf_dataset=bool(args.download_hf_dataset),
        cache_dir=out_dir / "_dataset_cache",
    )
    scenes = load_pilot_scenes(dataset_root, args.split, smoke_scenes=args.smoke_scenes)
    shard_idx = int(args.scene_shard_index)
    shard_count = int(args.scene_shard_count)
    if shard_count < 1 or not (0 <= shard_idx < shard_count):
        raise ValueError(f"Invalid shard ({shard_idx}/{shard_count}); require 0 <= index < count.")
    if shard_count > 1:
        scenes = [s for idx, s in enumerate(scenes) if idx % shard_count == shard_idx]
        logger.info("Running shard %d/%d (%d scenes).", shard_idx, shard_count, len(scenes))
    sigmas = [float(x) for x in args.sigmas.split(",") if x.strip()]
    drop_rates = [float(x) for x in args.drop_rates.split(",") if x.strip()]
    arms = _build_arm_specs(
        sigmas=sigmas,
        drop_rates=drop_rates,
        k_agents=args.k_agents,
        include_full_logit_ablation=bool(args.include_full_logit_ablation),
    )

    records_path = out_dir / "pilot_records.jsonl"
    existing_records, done_keys = _load_existing_keys(records_path) if args.resume else ([], set())
    if args.evaluate_only:
        report = evaluate_pilot_records(existing_records)
        (out_dir / "pilot_summary.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        md = render_pilot_markdown(report)
        (out_dir / "pilot_report.md").write_text(md, encoding="utf-8")
        logger.info("\n%s", md)
        return
    if not args.resume and records_path.exists():
        raise FileExistsError(f"{records_path} already exists; pass --resume or use a new --output-dir.")

    logger.info("Loading %s in BF16 on GPU...", args.model)
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    routers = discover_moe_routers(model)
    logger.info("Discovered %d MoE routers (E=%d, top_k=%d)", len(routers), routers[0].num_experts, routers[0].top_k)

    # Preload & resize images once to 768x768 for engine parity
    images_by_scene: dict[str, Image.Image] = {}
    for s in scenes:
        with Image.open(s["image_path"]) as im:
            images_by_scene[s["scene_id"]] = im.convert("RGB").resize(
                (args.image_size, args.image_size), Image.Resampling.BICUBIC
            )

    all_records = list(existing_records)
    with records_path.open("a", encoding="utf-8") as handle:
        for arm in arms:
            arm_id = arm["arm_id"]
            t0_arm = time.perf_counter()
            for scene in scenes:
                sid = scene["scene_id"]
                _view, prompt_text, _default_max = build_strategy_vlm_prompt(
                    strategy="volumetric_cot",
                    domain=scene["domain"],
                    target_description=scene["target_description"],
                )
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": images_by_scene[sid]},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
                chat_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
                try:
                    text_prompt = processor.apply_chat_template(messages, enable_thinking=False, **chat_kwargs)
                except TypeError:
                    text_prompt = processor.apply_chat_template(messages, **chat_kwargs)

                inputs = processor(
                    text=[text_prompt],
                    images=[images_by_scene[sid]],
                    return_tensors="pt",
                ).to(model.device)
                prompt_len = int(inputs["input_ids"].shape[-1])

                for agent_idx in range(int(arm["k"])):
                    if (arm_id, sid, agent_idx) in done_keys:
                        continue
                    seed = compute_agent_layer_seed(
                        split=args.split,
                        scene_id=sid,
                        arm_id=arm_id,
                        agent_idx=agent_idx,
                    )
                    hook_cfg = RoutingPerturbationConfig(
                        mode=arm["mode"],
                        sigma_route=arm["sigma"],
                        drop_rate=arm["drop"],
                        selection_only=arm["sel_only"],
                        agent_seed=seed,
                        record_max_tokens=33,
                    )
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": int(args.max_tokens),
                        "do_sample": bool(arm["temperature"] > 0.0),
                    }
                    if arm["temperature"] > 0.0:
                        gen_kwargs["temperature"] = float(arm["temperature"])
                        gen_kwargs["top_p"] = 1.0
                        gen_kwargs["top_k"] = 0
                        torch.manual_seed(seed & 0xFFFFFFFF)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(seed & 0xFFFFFFFF)

                    started = time.perf_counter()
                    with torch.inference_mode(), MoERoutingHookManager(model, hook_cfg, routers=routers) as mgr:
                        out_ids = model.generate(**inputs, **gen_kwargs)
                        expert_trace = mgr.get_expert_trace()
                        telemetry = mgr.get_telemetry_metadata()
                    latency_ms = (time.perf_counter() - started) * 1000.0

                    gen_tokens = out_ids[0, prompt_len:]
                    completion_tokens = int(gen_tokens.shape[-1])
                    raw_text = processor.decode(gen_tokens, skip_special_tokens=True)
                    finish_reason = "length" if completion_tokens >= int(args.max_tokens) else "stop"
                    parsed = parse_vlm_response(
                        raw_text,
                        finish_reason,
                        strategy="volumetric_cot",
                        completion_tokens=completion_tokens,
                        max_tokens=int(args.max_tokens),
                    )
                    rec = {
                        "arm_id": arm_id,
                        "scene_id": sid,
                        "domain": scene["domain"],
                        "true_count": scene["true_count"],
                        "fallback_count": scene["fallback_count"],
                        "agent_idx": agent_idx,
                        "seed": seed,
                        "mode": arm["mode"],
                        "sigma_route": arm["sigma"],
                        "drop_rate": arm["drop"],
                        "selection_only": arm["sel_only"],
                        "temperature": arm["temperature"],
                        "raw_text": raw_text,
                        "parsed_count": parsed.guess,
                        "valid": parsed.valid,
                        "failure_reason": parsed.failure_reason,
                        "completion_tokens": completion_tokens,
                        "latency_ms": latency_ms,
                        "telemetry": telemetry,
                        "expert_trace": expert_trace,
                    }
                    handle.write(json.dumps(rec) + "\n")
                    handle.flush()
                    all_records.append(rec)
                    done_keys.add((arm_id, sid, agent_idx))
            logger.info("Finished arm %s in %.1fs", arm_id, time.perf_counter() - t0_arm)

    report = evaluate_pilot_records(all_records)
    (out_dir / "pilot_summary.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md = render_pilot_markdown(report)
    (out_dir / "pilot_report.md").write_text(md, encoding="utf-8")
    logger.info("\n%s", md)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 0 MoE routing perturbation Go/No-Go pilot.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--dataset-archive", default=None)
    parser.add_argument("--download-hf-dataset", action="store_true")
    parser.add_argument("--split", default="orchestrator_dev_val")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sigmas", default="0.15,0.30,0.50,0.75,1.00")
    parser.add_argument("--drop-rates", default="0.10,0.25")
    parser.add_argument("--k-agents", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument(
        "--smoke-scenes", type=int, default=None, help="Balanced N-scene subset for 5-min calibration."
    )
    parser.add_argument("--include-full-logit-ablation", action="store_true")
    parser.add_argument("--scene-shard-index", type=int, default=0)
    parser.add_argument("--scene-shard-count", type=int, default=1)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_pilot(parse_args())
