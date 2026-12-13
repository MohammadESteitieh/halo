"""Multi-GPU sharded 30B persistent-MoE-routing rollout bank builder.

Generates an engine-parity HF BF16 rollout bank across all 5 disjoint splits
(orchestrator_train, orchestrator_dev_val, confirmatory, ood_transfer, kubricount_transfer)
for frozen Qwen/Qwen3-VL-30B-A3B-Instruct using the fixed volumetric_cot prompt:
  - 1x_greedy (sigma=0.0, T=0.0, K=1) on all splits
  - route_sigma_0.30 (sigma=0.30, T=0.0, selection_only=True, K=16) on all splits
  - 5x_temp_0.7 (sigma=0.0, T=0.7, K=5) on dev_val + all 3 held-out splits

Supports single-GPU preflight and multi-GPU launcher (--num-workers 8 on h200x8)
with a single upfront model/dataset prefetch and per-record incremental resume.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from competition.temp_alloc.moe_routing.router_hook import (
    MoERoutingHookManager,
    RoutingPerturbationConfig,
    compute_agent_layer_seed,
    discover_moe_routers,
)
from competition.temp_alloc.moe_routing.run_pilot import (
    DEFAULT_IMAGE_SIZE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    _ensure_dataset_extracted,
    build_strategy_vlm_prompt,
    load_pilot_scenes,
    parse_vlm_response,
)

logger = logging.getLogger(__name__)

ALL_SPLITS = (
    "orchestrator_train",
    "orchestrator_dev_val",
    "confirmatory",
    "ood_transfer",
    "kubricount_transfer",
)
TEMP_EVAL_SPLITS = frozenset(
    {"orchestrator_dev_val", "confirmatory", "ood_transfer", "kubricount_transfer"}
)


def _load_all_tasks(
    dataset_root: Path,
    splits: Sequence[str],
    *,
    smoke_scenes: int | None = None,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for split in splits:
        scenes = load_pilot_scenes(dataset_root, split, smoke_scenes=smoke_scenes)
        for s in scenes:
            row = dict(s)
            row["split"] = split
            tasks.append(row)
    return tasks


def _arms_for_split(split: str, *, k_route: int, k_temp: int, sigma_route: float) -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = [
        {
            "arm_id": "1x_greedy",
            "k": 1,
            "temperature": 0.0,
            "mode": "none",
            "sigma": 0.0,
            "sel_only": True,
        },
        {
            "arm_id": f"route_sigma_{sigma_route:.2f}",
            "k": k_route,
            "temperature": 0.0,
            "mode": "gaussian_bias",
            "sigma": sigma_route,
            "sel_only": True,
        },
    ]
    if split in TEMP_EVAL_SPLITS and k_temp > 0:
        arms.append(
            {
                "arm_id": "5x_temp_0.7",
                "k": k_temp,
                "temperature": 0.7,
                "mode": "none",
                "sigma": 0.0,
                "sel_only": True,
            }
        )
    return arms


def _load_done_keys(path: Path) -> set[tuple[str, str, str, int]]:
    done: set[tuple[str, str, str, int]] = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        done.add((str(r["split"]), str(r["arm_id"]), str(r["scene_id"]), int(r["agent_idx"])))
    return done


def run_worker(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    dataset_root = _ensure_dataset_extracted(
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        dataset_archive=Path(args.dataset_archive) if args.dataset_archive else None,
        download_hf_dataset=bool(args.download_hf_dataset),
        cache_dir=Path(args.dataset_cache_dir) if args.dataset_cache_dir else (out_dir / "_dataset_cache"),
    )
    all_tasks = _load_all_tasks(dataset_root, splits, smoke_scenes=args.smoke_scenes)
    shard_idx = int(args.shard_index)
    shard_count = int(args.shard_count)
    tasks = [t for i, t in enumerate(all_tasks) if i % shard_count == shard_idx]
    logger.info(
        "[shard %d/%d] Assigned %d/%d scenes across splits=%s",
        shard_idx,
        shard_count,
        len(tasks),
        len(all_tasks),
        splits,
    )

    shard_path = out_dir / f"shard_{shard_idx:02d}_of_{shard_count:02d}.jsonl"
    done_keys = _load_done_keys(shard_path) if args.resume else set()
    logger.info("[shard %d/%d] Existing records: %d", shard_idx, shard_count, len(done_keys))

    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else "auto",
    )
    model.eval()
    routers = discover_moe_routers(model)
    logger.info(
        "[shard %d/%d] Loaded %s in %.1fs (%d MoE routers, E=%d, top_k=%d)",
        shard_idx,
        shard_count,
        args.model,
        time.perf_counter() - t_load,
        len(routers),
        routers[0].num_experts,
        routers[0].top_k,
    )

    n_done_new = 0
    t_start = time.perf_counter()
    with shard_path.open("a", encoding="utf-8") as handle:
        for s_idx, scene in enumerate(tasks):
            split = scene["split"]
            sid = scene["scene_id"]
            arms = _arms_for_split(
                split,
                k_route=int(args.k_route),
                k_temp=int(args.k_temp),
                sigma_route=float(args.sigma_route),
            )
            pending_any = any(
                (split, arm["arm_id"], sid, agent_idx) not in done_keys
                for arm in arms
                for agent_idx in range(int(arm["k"]))
            )
            if not pending_any:
                continue

            with Image.open(scene["image_path"]) as im:
                pil_img = im.convert("RGB").resize(
                    (int(args.image_size), int(args.image_size)), Image.Resampling.BICUBIC
                )

            _view, prompt_text, _default_max = build_strategy_vlm_prompt(
                strategy="volumetric_cot",
                domain=scene["domain"],
                target_description=scene["target_description"],
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            chat_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            try:
                text_prompt = processor.apply_chat_template(messages, enable_thinking=False, **chat_kwargs)
            except TypeError:
                text_prompt = processor.apply_chat_template(messages, **chat_kwargs)

            inputs = processor(text=[text_prompt], images=[pil_img], return_tensors="pt").to(model.device)
            prompt_len = int(inputs["input_ids"].shape[-1])

            for arm in arms:
                arm_id = arm["arm_id"]
                for agent_idx in range(int(arm["k"])):
                    key = (split, arm_id, sid, agent_idx)
                    if key in done_keys:
                        continue
                    seed = compute_agent_layer_seed(
                        split=split,
                        scene_id=sid,
                        arm_id=arm_id,
                        agent_idx=agent_idx,
                    )
                    hook_cfg = RoutingPerturbationConfig(
                        mode=arm["mode"],
                        sigma_route=float(arm["sigma"]),
                        drop_rate=0.0,
                        selection_only=bool(arm["sel_only"]),
                        agent_seed=seed,
                        record_max_tokens=0,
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
                    with torch.inference_mode(), MoERoutingHookManager(model, hook_cfg, routers=routers):
                        out_ids = model.generate(**inputs, **gen_kwargs)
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
                        "split": split,
                        "arm_id": arm_id,
                        "scene_id": sid,
                        "domain": scene["domain"],
                        "true_count": scene["true_count"],
                        "fallback_count": scene["fallback_count"],
                        "agent_idx": agent_idx,
                        "seed": seed,
                        "mode": arm["mode"],
                        "sigma_route": float(arm["sigma"]),
                        "selection_only": bool(arm["sel_only"]),
                        "temperature": float(arm["temperature"]),
                        "parsed_count": parsed.guess,
                        "valid": parsed.valid,
                        "failure_reason": parsed.failure_reason,
                        "completion_tokens": completion_tokens,
                        "latency_ms": round(latency_ms, 1),
                    }
                    handle.write(json.dumps(rec) + "\n")
                    handle.flush()
                    done_keys.add(key)
                    n_done_new += 1

            if (s_idx + 1) % 5 == 0 or (s_idx + 1) == len(tasks):
                elapsed = time.perf_counter() - t_start
                rate = elapsed / max(1, n_done_new)
                logger.info(
                    "[shard %d/%d] Scene %d/%d (%s) | new_calls=%d | %.2fs/call | elapsed=%.1f min",
                    shard_idx,
                    shard_count,
                    s_idx + 1,
                    len(tasks),
                    split,
                    n_done_new,
                    rate,
                    elapsed / 60.0,
                )

    logger.info(
        "[shard %d/%d] COMPLETE: %d new calls in %.1f min (%.2fs/call)",
        shard_idx,
        shard_count,
        n_done_new,
        (time.perf_counter() - t_start) / 60.0,
        (time.perf_counter() - t_start) / max(1, n_done_new),
    )


def merge_and_summarize(out_dir: Path, sigma_route: float = 0.30) -> dict[str, Any]:
    shard_files = sorted(out_dir.glob("shard_*_of_*.jsonl"))
    dedup: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for sf in shard_files:
        for line in sf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (str(r["split"]), str(r["arm_id"]), str(r["scene_id"]), int(r["agent_idx"]))
            dedup[key] = r

    merged_path = out_dir / "rollout_bank.jsonl"
    ordered_keys = sorted(dedup.keys())
    with merged_path.open("w", encoding="utf-8") as f:
        for k in ordered_keys:
            f.write(json.dumps(dedup[k]) + "\n")

    # Quick summary by split & arm (plus prefix K=1..16 for route_sigma)
    by_split_arm_scene: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for k in ordered_keys:
        r = dedup[k]
        by_split_arm_scene.setdefault((r["split"], r["arm_id"]), {}).setdefault(r["scene_id"], []).append(r)

    def _agg_sle(rows: list[dict[str, Any]]) -> tuple[float, float]:
        vals = [int(x["parsed_count"]) for x in rows if x.get("valid") and x.get("parsed_count")]
        if not vals:
            vals = [float(rows[0]["fallback_count"])]
        pred = float(statistics.median(vals))
        gt = float(rows[0]["true_count"])
        sle = (math.log10(max(1.0, pred)) - math.log10(max(1.0, gt))) ** 2
        mae = abs(pred - gt)
        return sle, mae

    summary: dict[str, Any] = {"total_records": len(ordered_keys), "splits": {}}
    route_arm = f"route_sigma_{sigma_route:.2f}"
    for (split, arm_id), scene_map in sorted(by_split_arm_scene.items()):
        sles, maes = [], []
        n_valid = 0
        n_total = 0
        for sid, rows in sorted(scene_map.items()):
            rows_sorted = sorted(rows, key=lambda x: int(x["agent_idx"]))
            s, m = _agg_sle(rows_sorted)
            sles.append(s)
            maes.append(m)
            n_valid += sum(1 for x in rows_sorted if x.get("valid"))
            n_total += len(rows_sorted)
        entry: dict[str, Any] = {
            "n_scenes": len(scene_map),
            "n_calls": n_total,
            "valid_rate": round(n_valid / max(1, n_total), 4),
            "mean_sle": round(statistics.mean(sles), 6),
            "median_sle": round(statistics.median(sles), 6),
            "mae": round(statistics.mean(maes), 2),
        }
        if arm_id == route_arm:
            k_prefix: dict[str, float] = {}
            max_k = max(len(v) for v in scene_map.values())
            for k_val in range(1, max_k + 1):
                ks = [
                    _agg_sle(sorted(rows, key=lambda x: int(x["agent_idx"]))[:k_val])[0]
                    for rows in scene_map.values()
                ]
                k_prefix[str(k_val)] = round(statistics.mean(ks), 6)
            entry["prefix_k_mean_sle"] = k_prefix
        summary["splits"].setdefault(split, {})[arm_id] = entry

    (out_dir / "rollout_bank_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Merged %d records into %s", len(ordered_keys), merged_path)
    logger.info("Summary:\n%s", json.dumps(summary, indent=2))
    return summary


def run_launcher(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.dataset_cache_dir) if args.dataset_cache_dir else (out_dir / "_dataset_cache")

    logger.info("Prefetching dataset once to %s...", cache_dir)
    _ensure_dataset_extracted(
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        dataset_archive=Path(args.dataset_archive) if args.dataset_archive else None,
        download_hf_dataset=bool(args.download_hf_dataset),
        cache_dir=cache_dir,
    )
    logger.info("Prefetching model %s once to HF_HOME=%s...", args.model, os.environ.get("HF_HOME"))
    snapshot_download(repo_id=args.model)

    num_workers = int(args.num_workers)
    procs: list[subprocess.Popen[bytes]] = []
    for rank in range(num_workers):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(rank)
        cmd = [
            sys.executable,
            "-m",
            "competition.temp_alloc.moe_routing.build_rollout_bank",
            "--worker",
            "--model",
            args.model,
            "--splits",
            args.splits,
            "--output-dir",
            str(out_dir),
            "--dataset-cache-dir",
            str(cache_dir),
            "--k-route",
            str(args.k_route),
            "--k-temp",
            str(args.k_temp),
            "--sigma-route",
            str(args.sigma_route),
            "--max-tokens",
            str(args.max_tokens),
            "--image-size",
            str(args.image_size),
            "--shard-index",
            str(rank),
            "--shard-count",
            str(num_workers),
        ]
        if args.download_hf_dataset:
            cmd.append("--download-hf-dataset")
        if args.dataset_dir:
            cmd.extend(["--dataset-dir", args.dataset_dir])
        if args.dataset_archive:
            cmd.extend(["--dataset-archive", args.dataset_archive])
        if args.smoke_scenes is not None:
            cmd.extend(["--smoke-scenes", str(args.smoke_scenes)])
        if args.resume:
            cmd.append("--resume")
        logger.info("Spawning worker %d/%d on GPU %d", rank, num_workers, rank)
        procs.append(subprocess.Popen(cmd, env=env))

    exit_codes = [p.wait() for p in procs]
    if any(code != 0 for code in exit_codes):
        raise RuntimeError(f"One or more workers failed: exit_codes={exit_codes}")
    merge_and_summarize(out_dir, sigma_route=float(args.sigma_route))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 30B persistent-MoE-routing rollout bank.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--splits", default=",".join(ALL_SPLITS))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--dataset-archive", default=None)
    p.add_argument("--dataset-cache-dir", default=None)
    p.add_argument("--download-hf-dataset", action="store_true")
    p.add_argument("--k-route", type=int, default=16)
    p.add_argument("--k-temp", type=int, default=5)
    p.add_argument("--sigma-route", type=float, default=0.30)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument("--smoke-scenes", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.merge_only:
        merge_and_summarize(Path(args.output_dir), sigma_route=float(args.sigma_route))
    elif args.worker or int(args.num_workers) == 1:
        run_worker(args)
        if not args.worker:
            merge_and_summarize(Path(args.output_dir), sigma_route=float(args.sigma_route))
    else:
        run_launcher(args)


if __name__ == "__main__":
    main()
