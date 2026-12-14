"""Jev (Qwen3-VL-4B-Instruct) rollout sampler for Halo Offline GRPO and 3-seed evaluator.

Subcommands:
  sample    Sample G completions per scene from base or LoRA Jev, score exact rewards from the
            30B MoE rollout bank, and emit Halo OfflineGRPOTrainer VLM JSONL.
  eval      Evaluate base or LoRA Jev across dev_val + all 3 untouched held-out splits (3 seeds)
            against engine-parity static controls (1x_greedy, 5x_temp_0.7, 5x/16x route_sigma_0.30).
  calibrate Print dev_val oracle Pareto grid for choosing lambda_compute before held-out eval.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scipy.stats import wilcoxon

from competition.temp_alloc.moe_routing.jev_router import (
    JEV_SYSTEM_PROMPT,
    bootstrap_paired_bca,
    build_jev_user_prompt,
    calibrate_lambda_on_dev,
    confidence_to_k,
    eval_scene_for_seed,
    expected_scene_sle_by_k,
    load_rollout_bank,
    parse_jev_response,
    score_jev_reward,
)
from competition.temp_alloc.moe_routing.run_pilot import (
    _ensure_dataset_extracted,
    load_pilot_scenes,
)

logger = logging.getLogger(__name__)

DEFAULT_JEV_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_JEV_IMAGE_SIZE = 512
EVAL_SPLITS = ("orchestrator_dev_val", "confirmatory", "ood_transfer", "kubricount_transfer")


def _load_jev_model(model_id: str, adapter_path: str | None = None):
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    processor = AutoProcessor.from_pretrained(model_id)
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else "auto",
    )
    if adapter_path:
        from peft import PeftModel  # noqa: PLC0415

        logger.info("Loading LoRA adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, processor


def _prepare_resized_image(src_path: str, cache_dir: Path, scene_id: str, image_size: int) -> Path:
    from PIL import Image  # noqa: PLC0415

    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{scene_id}_{image_size}.png"
    if not dst.is_file():
        with Image.open(src_path) as im:
            im.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC).save(dst)
    return dst


def _format_jev_messages(img_path: str, *, domain: str, target_description: str, k_cap: int) -> list[dict[str, Any]]:
    user_text = build_jev_user_prompt(domain=domain, target_description=target_description, k_cap=k_cap)
    return [
        {"role": "system", "content": [{"type": "text", "text": JEV_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "path": img_path},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def _generate_jev_completions(
    model,
    processor,
    pil_image,
    *,
    domain: str,
    target_description: str,
    k_cap: int,
    num_return_sequences: int,
    temperature: float,
    max_new_tokens: int,
    seed: int,
) -> list[str]:
    import torch  # noqa: PLC0415

    user_text = build_jev_user_prompt(domain=domain, target_description=target_description, k_cap=k_cap)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": JEV_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    chat_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    try:
        prompt_text = processor.apply_chat_template(messages, enable_thinking=False, **chat_kwargs)
    except TypeError:
        prompt_text = processor.apply_chat_template(messages, **chat_kwargs)

    inputs = processor(text=[prompt_text], images=[pil_image], return_tensors="pt").to(model.device)
    prompt_len = int(inputs["input_ids"].shape[-1])

    torch.manual_seed(seed & 0xFFFFFFFF)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed & 0xFFFFFFFF)

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "num_return_sequences": int(num_return_sequences) if do_sample else 1,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = 0.95

    with torch.inference_mode():
        out_ids = model.generate(**inputs, **gen_kwargs)

    texts: list[str] = []
    for row in out_ids:
        gen_tokens = row[prompt_len:]
        texts.append(processor.decode(gen_tokens, skip_special_tokens=True).strip())
    return texts



def _resolve_rollout_bank(bank_arg: str, cache_dir: Path) -> Path:
    local = Path(bank_arg)
    if local.is_file():
        return local
    if "/" in bank_arg and not bank_arg.startswith(("/", ".")):
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        cache_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=bank_arg,
            filename="rollout_bank.jsonl",
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        return Path(downloaded)
    raise FileNotFoundError(f"Rollout bank not found locally or as HF dataset repo: {bank_arg}")


def cmd_sample(args: argparse.Namespace) -> None:
    from PIL import Image  # noqa: PLC0415

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img_cache = Path(args.image_cache_dir)

    dataset_root = _ensure_dataset_extracted(
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        dataset_archive=Path(args.dataset_archive) if args.dataset_archive else None,
        download_hf_dataset=bool(args.download_hf_dataset),
        cache_dir=Path(args.dataset_cache_dir),
    )
    bank = load_rollout_bank(_resolve_rollout_bank(args.rollout_bank, Path(getattr(args, 'dataset_cache_dir', '/tmp/dataset_cache'))))
    scenes = load_pilot_scenes(dataset_root, args.split)
    model, processor = _load_jev_model(args.model, args.adapter_path)

    rows_out: list[dict[str, Any]] = []
    n_valid = 0
    n_total = 0
    n_non_degen = 0
    all_ks: list[int] = []
    all_rewards: list[float] = []
    t0 = time.perf_counter()

    for idx, scene in enumerate(scenes):
        sid = scene["scene_id"]
        arm_map = bank[(args.split, sid)]
        sle_by_k = expected_scene_sle_by_k(
            arm_map,
            k_cap=int(args.k_cap),
            route_arm=args.route_arm,
            n_bootstrap_subsets=64,
            seed=42,
        )
        img_file = _prepare_resized_image(scene["image_path"], img_cache, sid, int(args.image_size))
        with Image.open(img_file) as im:
            pil_img = im.convert("RGB")

        completions_text = _generate_jev_completions(
            model,
            processor,
            pil_img,
            domain=scene["domain"],
            target_description=scene["target_description"],
            k_cap=int(args.k_cap),
            num_return_sequences=int(args.group_size),
            temperature=float(args.temperature),
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed) + idx * 1009,
        )

        # Optionally include a high-T exploratory draw if all G samples collapsed to identical K
        rewards: list[float] = []
        ks_scene: list[int] = []
        for txt in completions_text:
            parsed = parse_jev_response(txt)
            r, k_eff = score_jev_reward(
                parsed=parsed,
                sle_by_k=sle_by_k,
                k_cap=int(args.k_cap),
                lambda_compute=float(args.lambda_compute),
            )
            rewards.append(round(float(r), 6))
            ks_scene.append(k_eff)
            n_valid += int(parsed.valid)
            n_total += 1
            all_ks.append(k_eff)
            all_rewards.append(r)

        if max(rewards) - min(rewards) > 1e-9:
            n_non_degen += 1

        prompt_msgs = _format_jev_messages(
            str(img_file),
            domain=scene["domain"],
            target_description=scene["target_description"],
            k_cap=int(args.k_cap),
        )
        rows_out.append(
            {
                "prompt": prompt_msgs,
                "completions": [[{"role": "assistant", "content": txt}] for txt in completions_text],
                "rewards": rewards,
            }
        )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(scenes):
            logger.info(
                "Sampled %d/%d scenes (%.1fs) | valid=%.1f%% | non_degen=%d/%d | avg_K=%.2f | mean_R=%.5f",
                idx + 1,
                len(scenes),
                time.perf_counter() - t0,
                100.0 * n_valid / max(1, n_total),
                n_non_degen,
                idx + 1,
                statistics.mean(all_ks),
                statistics.mean(all_rewards),
            )

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows_out:
            f.write(json.dumps(row) + "\n")

    stats = {
        "split": args.split,
        "model": args.model,
        "adapter_path": args.adapter_path,
        "k_cap": int(args.k_cap),
        "lambda_compute": float(args.lambda_compute),
        "group_size": int(args.group_size),
        "n_scenes": len(scenes),
        "valid_rate": round(n_valid / max(1, n_total), 4),
        "non_degenerate_groups": n_non_degen,
        "non_degenerate_frac": round(n_non_degen / max(1, len(scenes)), 4),
        "avg_k": round(statistics.mean(all_ks), 3),
        "mean_reward": round(statistics.mean(all_rewards), 6),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %d Halo Offline GRPO groups to %s\n%s", len(rows_out), out_path, json.dumps(stats, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    from PIL import Image  # noqa: PLC0415

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_cache = Path(args.image_cache_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    dataset_root = _ensure_dataset_extracted(
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        dataset_archive=Path(args.dataset_archive) if args.dataset_archive else None,
        download_hf_dataset=bool(args.download_hf_dataset),
        cache_dir=Path(args.dataset_cache_dir),
    )
    bank = load_rollout_bank(_resolve_rollout_bank(args.rollout_bank, Path(getattr(args, 'dataset_cache_dir', '/tmp/dataset_cache'))))
    model, processor = _load_jev_model(args.model, args.adapter_path)

    summary: dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "adapter_path": args.adapter_path,
        "k_cap": int(args.k_cap),
        "lambda_compute": float(args.lambda_compute),
        "seeds": seeds,
        "splits": {},
    }
    per_scene_records: list[dict[str, Any]] = []

    for split in splits:
        scenes = load_pilot_scenes(dataset_root, split)
        jev_sles_all: list[float] = []
        jev_maes_all: list[float] = []
        jev_ks_all: list[int] = []
        jev_confs_all: list[float] = []
        jev_valid_all: list[int] = []
        jev_rewards_all: list[float] = []

        ctrl_sles: dict[str, list[float]] = {
            "1x_greedy": [],
            "5x_temp_0.7": [],
            "5x_route_0.30": [],
            "16x_route_0.30": [],
        }
        ctrl_maes: dict[str, list[float]] = {k: [] for k in ctrl_sles}
        per_seed_summary: dict[str, Any] = {}

        greedy_cache: dict[str, list[str]] = {}
        for seed in seeds:
            seed_sles, seed_maes, seed_ks = [], [], []
            for idx, scene in enumerate(scenes):
                sid = scene["scene_id"]
                arm_map = bank[(split, sid)]
                if float(args.eval_temperature) <= 0.0 and sid in greedy_cache:
                    txts = greedy_cache[sid]
                else:
                    img_file = _prepare_resized_image(scene["image_path"], img_cache, sid, int(args.image_size))
                    with Image.open(img_file) as im:
                        pil_img = im.convert("RGB")

                    # Greedy Jev inference for deterministic decision per scene (or slight T if requested)
                    txts = _generate_jev_completions(
                        model,
                        processor,
                        pil_img,
                        domain=scene["domain"],
                        target_description=scene["target_description"],
                        k_cap=int(args.k_cap),
                        num_return_sequences=1,
                        temperature=float(args.eval_temperature),
                        max_new_tokens=int(args.max_new_tokens),
                        seed=seed * 10000 + idx,
                    )
                    if float(args.eval_temperature) <= 0.0:
                        greedy_cache[sid] = txts
                parsed = parse_jev_response(txts[0])
                conf = parsed.confidence if (parsed.valid and parsed.confidence is not None) else 0.5
                k_chosen = confidence_to_k(conf, k_cap=int(args.k_cap)) if parsed.valid else 1

                pred, sle, mae = eval_scene_for_seed(
                    arm_map, k=k_chosen, eval_seed=seed, route_arm=args.route_arm
                )
                cost_frac = 0.0 if int(args.k_cap) <= 1 else (k_chosen - 1) / float(int(args.k_cap) - 1)
                rew = -sle - float(args.lambda_compute) * cost_frac if parsed.valid else -1.0

                seed_sles.append(sle)
                seed_maes.append(mae)
                seed_ks.append(k_chosen)

                jev_sles_all.append(sle)
                jev_maes_all.append(mae)
                jev_ks_all.append(k_chosen)
                jev_confs_all.append(conf)
                jev_valid_all.append(int(parsed.valid))
                jev_rewards_all.append(rew)

                # Engine-parity static controls on the exact same scene & seed
                _, g_sle, g_mae = eval_scene_for_seed(arm_map, k=1, eval_seed=seed, route_arm=args.route_arm)
                ctrl_sles["1x_greedy"].append(g_sle)
                ctrl_maes["1x_greedy"].append(g_mae)

                _, r5_sle, r5_mae = eval_scene_for_seed(arm_map, k=5, eval_seed=seed, route_arm=args.route_arm)
                ctrl_sles["5x_route_0.30"].append(r5_sle)
                ctrl_maes["5x_route_0.30"].append(r5_mae)

                _, r16_sle, r16_mae = eval_scene_for_seed(arm_map, k=16, eval_seed=seed, route_arm=args.route_arm)
                ctrl_sles["16x_route_0.30"].append(r16_sle)
                ctrl_maes["16x_route_0.30"].append(r16_mae)

                if "5x_temp_0.7" in arm_map:
                    from competition.temp_alloc.moe_routing.jev_router import aggregate_prediction, compute_sle

                    t_pred = aggregate_prediction(arm_map["5x_temp_0.7"])
                    gt = float(arm_map["1x_greedy"][0]["true_count"])
                    t_sle = compute_sle(t_pred, gt)
                    t_mae = abs(t_pred - gt)
                    ctrl_sles["5x_temp_0.7"].append(t_sle)
                    ctrl_maes["5x_temp_0.7"].append(t_mae)

                per_scene_records.append(
                    {
                        "label": args.label,
                        "split": split,
                        "seed": seed,
                        "scene_id": sid,
                        "domain": scene["domain"],
                        "true_count": scene["true_count"],
                        "raw_text": txts[0],
                        "valid": parsed.valid,
                        "confidence": round(conf, 4),
                        "k_chosen": k_chosen,
                        "pred": round(pred, 2),
                        "sle": round(sle, 6),
                        "mae": round(mae, 3),
                        "reward": round(rew, 6),
                        "greedy_sle": round(g_sle, 6),
                        "route5_sle": round(r5_sle, 6),
                        "route16_sle": round(r16_sle, 6),
                    }
                )
            per_seed_summary[str(seed)] = {
                "mean_sle": round(statistics.mean(seed_sles), 6),
                "mae": round(statistics.mean(seed_maes), 2),
                "avg_k": round(statistics.mean(seed_ks), 2),
            }

        # Paired stats vs static controls (averaging across seeds per scene for clean N=n_scenes pairing)
        n_sc = len(scenes)
        jev_by_scene = [
            statistics.mean(jev_sles_all[s_idx * n_sc + i] for s_idx in range(len(seeds)))
            for i in range(n_sc)
        ]
        contrasts: dict[str, Any] = {}
        for cname, cvals in ctrl_sles.items():
            if len(cvals) != len(jev_sles_all):
                continue
            ctrl_by_scene = [
                statistics.mean(cvals[s_idx * n_sc + i] for s_idx in range(len(seeds)))
                for i in range(n_sc)
            ]
            diffs = [a - b for a, b in zip(jev_by_scene, ctrl_by_scene, strict=True)]
            nz = [d for d in diffs if abs(d) > 1e-12]
            p_val = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            lo, hi = bootstrap_paired_bca(diffs)
            wins = sum(1 for d in diffs if d < -1e-12)
            losses = sum(1 for d in diffs if d > 1e-12)
            ties = n_sc - wins - losses
            contrasts[f"vs_{cname}"] = {
                "ctrl_mean_sle": round(statistics.mean(ctrl_by_scene), 6),
                "ctrl_mae": round(statistics.mean(ctrl_maes[cname]), 2),
                "mean_diff": round(statistics.mean(diffs), 6),
                "rel_change_pct": round(100.0 * statistics.mean(diffs) / max(1e-9, statistics.mean(ctrl_by_scene)), 2),
                "ci_95": [round(lo, 6), round(hi, 6)],
                "wilcoxon_p": round(p_val, 6),
                "w_l_t": f"{wins}W/{losses}L/{ties}T",
            }

        summary["splits"][split] = {
            "n_scenes": n_sc,
            "n_episodes": len(jev_sles_all),
            "valid_rate": round(sum(jev_valid_all) / max(1, len(jev_valid_all)), 4),
            "mean_sle": round(statistics.mean(jev_sles_all), 6),
            "median_sle": round(statistics.median(jev_sles_all), 6),
            "mae": round(statistics.mean(jev_maes_all), 2),
            "avg_k": round(statistics.mean(jev_ks_all), 2),
            "frac_k1": round(sum(1 for k in jev_ks_all if k == 1) / max(1, len(jev_ks_all)), 3),
            "mean_confidence": round(statistics.mean(jev_confs_all), 3),
            "mean_reward": round(statistics.mean(jev_rewards_all), 6),
            "per_seed": per_seed_summary,
            "contrasts": contrasts,
        }

    # Aggregate across the 3 held-out splits (190 scenes) if all present
    heldout_names = ["confirmatory", "ood_transfer", "kubricount_transfer"]
    if all(h in summary["splits"] for h in heldout_names):
        ho_recs = [r for r in per_scene_records if r["split"] in heldout_names]
        summary["heldout_190_overall"] = {
            "n_episodes": len(ho_recs),
            "mean_sle": round(statistics.mean(r["sle"] for r in ho_recs), 6),
            "median_sle": round(statistics.median(r["sle"] for r in ho_recs), 6),
            "mae": round(statistics.mean(r["mae"] for r in ho_recs), 2),
            "avg_k": round(statistics.mean(r["k_chosen"] for r in ho_recs), 2),
            "frac_k1": round(sum(1 for r in ho_recs if r["k_chosen"] == 1) / max(1, len(ho_recs)), 3),
            "mean_reward": round(statistics.mean(r["reward"] for r in ho_recs), 6),
            "valid_rate": round(sum(1 for r in ho_recs if r["valid"]) / max(1, len(ho_recs)), 4),
            "greedy_mean_sle": round(statistics.mean(r["greedy_sle"] for r in ho_recs), 6),
            "route5_mean_sle": round(statistics.mean(r["route5_sle"] for r in ho_recs), 6),
            "route16_mean_sle": round(statistics.mean(r["route16_sle"] for r in ho_recs), 6),
        }

    (out_dir / f"{args.label}_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / f"{args.label}_eval_records.jsonl").open("w", encoding="utf-8") as f:
        for r in per_scene_records:
            f.write(json.dumps(r) + "\n")
    logger.info("EVAL [%s] COMPLETE:\n%s", args.label, json.dumps(summary, indent=2))


def cmd_calibrate(args: argparse.Namespace) -> None:
    bank = load_rollout_bank(_resolve_rollout_bank(args.rollout_bank, Path(getattr(args, 'dataset_cache_dir', '/tmp/dataset_cache'))))
    for k_cap in (5, 16):
        res = calibrate_lambda_on_dev(bank, split=args.split, k_cap=k_cap, route_arm=args.route_arm)
        print(json.dumps(res, indent=2))



def cmd_merge_grpo(args: argparse.Namespace) -> None:
    """Pool completions & rewards across multiple iterative GRPO sampling rounds per scene prompt."""
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for raw_in in args.inputs:
        in_path = Path(raw_in)
        with in_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = json.dumps(row["prompt"], sort_keys=True)
                if key not in merged:
                    merged[key] = {
                        "prompt": row["prompt"],
                        "completions": list(row["completions"]),
                        "rewards": list(row["rewards"]),
                    }
                    order.append(key)
                else:
                    merged[key]["completions"].extend(row["completions"])
                    merged[key]["rewards"].extend(row["rewards"])

    n_non_degen = 0
    total_comps = 0
    with out_path.open("w", encoding="utf-8") as f:
        for key in order:
            row = merged[key]
            rews = row["rewards"]
            total_comps += len(rews)
            if rews and (max(rews) - min(rews) > 1e-9):
                n_non_degen += 1
            f.write(json.dumps(row) + "\n")
    logger.info(
        "Merged %d inputs -> %d groups (%d total completions, %d non-degenerate) at %s",
        len(args.inputs),
        len(order),
        total_comps,
        n_non_degen,
        out_path,
    )



def _expected_sle_u_stat(
    arm_map: dict[str, list[dict[str, Any]]],
    *,
    k: int,
    route_arm: str,
    n_boot: int,
    rng,
) -> float:
    from competition.temp_alloc.moe_routing.jev_router import aggregate_prediction, compute_sle

    gt = float(arm_map["1x_greedy"][0]["true_count"])
    if k <= 1:
        pred = aggregate_prediction(arm_map["1x_greedy"])
        return compute_sle(pred, gt)
    route_rows = sorted(arm_map[route_arm], key=lambda r: int(r["agent_idx"]))
    if k >= len(route_rows):
        pred = aggregate_prediction(route_rows)
        return compute_sle(pred, gt)
    vals = []
    for _ in range(n_boot):
        sub = rng.sample(route_rows, k)
        vals.append(compute_sle(aggregate_prediction(sub), gt))
    return float(statistics.mean(vals))


def cmd_build_counterfactual(args: argparse.Namespace) -> None:
    import random  # noqa: PLC0415

    bank = load_rollout_bank(
        _resolve_rollout_bank(args.rollout_bank, Path(getattr(args, "dataset_cache_dir", "/tmp/dataset_cache")))
    )
    dataset_root = _ensure_dataset_extracted(
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        dataset_archive=Path(args.dataset_archive) if args.dataset_archive else None,
        download_hf_dataset=bool(args.download_hf_dataset),
        cache_dir=Path(args.dataset_cache_dir),
    )
    scenes = load_pilot_scenes(dataset_root, args.split)
    img_cache = Path(args.image_cache_dir)

    # Optionally reuse natural visual cues / reasons produced by base 4B in an earlier rollout file
    reason_by_img: dict[str, str] = {}
    if args.base_rollout_jsonl and Path(args.base_rollout_jsonl).is_file():
        with Path(args.base_rollout_jsonl).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                img_p = ""
                for msg in row.get("prompt", []):
                    for part in msg.get("content", []):
                        if isinstance(part, dict) and part.get("type") == "image":
                            img_p = str(part.get("path", ""))
                for comp in row.get("completions", []):
                    txt = comp[0]["content"] if isinstance(comp, list) and comp else ""
                    try:
                        obj = json.loads(txt)
                        if isinstance(obj, dict) and isinstance(obj.get("reason"), str) and obj["reason"].strip():
                            reason_by_img[Path(img_p).name] = obj["reason"].strip()
                            break
                    except Exception:
                        pass

    k_cap = int(args.k_cap)
    if k_cap == 16:
        grid = [
            ("easy", 0.98),
            ("easy", 0.90),
            ("medium", 0.82),
            ("medium", 0.70),
            ("medium", 0.52),
            ("hard", 0.35),
            ("hard", 0.15),
            ("hard", 0.02),
        ]
    elif k_cap == 5:
        grid = [
            ("easy", 0.95),
            ("easy", 0.75),
            ("medium", 0.55),
            ("hard", 0.35),
            ("hard", 0.10),
        ]
    else:
        grid = [
            ("easy", 0.98),
            ("medium", 0.75),
            ("medium", 0.50),
            ("hard", 0.25),
            ("hard", 0.02),
        ]

    rng = random.Random(int(args.seed))
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, Any]] = []
    best_k_counts: dict[int, int] = {}
    all_rewards: list[float] = []
    for scene in scenes:
        sid = scene["scene_id"]
        arm_map = bank.get((args.split, sid))
        if not arm_map or "1x_greedy" not in arm_map or args.route_arm not in arm_map:
            continue
        img_file = _prepare_resized_image(scene["image_path"], img_cache, sid, int(args.image_size))
        prompt_msgs = _format_jev_messages(
            str(img_file),
            domain=scene["domain"],
            target_description=scene["target_description"],
            k_cap=k_cap,
        )
        reason = reason_by_img.get(img_file.name, f"Visual counting assessment for {scene['target_description']}")
        completions = []
        rewards = []
        ks = []
        for diff_lbl, conf in grid:
            k_val = confidence_to_k(conf, k_cap=k_cap)
            esle = _expected_sle_u_stat(
                arm_map, k=k_val, route_arm=args.route_arm, n_boot=int(args.n_boot), rng=rng
            )
            cost_frac = 0.0 if k_cap <= 1 else (k_val - 1) / float(k_cap - 1)
            rew = -esle - float(args.lambda_compute) * cost_frac
            txt = json.dumps({"difficulty": diff_lbl, "reason": reason, "confidence": round(conf, 2)})
            completions.append([{"role": "assistant", "content": txt}])
            rewards.append(round(rew, 6))
            ks.append(k_val)
            all_rewards.append(rew)
        best_i = max(range(len(rewards)), key=lambda i: rewards[i])
        best_k_counts[ks[best_i]] = best_k_counts.get(ks[best_i], 0) + 1
        rows_out.append({"prompt": prompt_msgs, "completions": completions, "rewards": rewards})

    with out_path.open("w", encoding="utf-8") as f:
        for row in rows_out:
            f.write(json.dumps(row) + "\n")

    stats = {
        "mode": "counterfactual_u_stat",
        "split": args.split,
        "k_cap": k_cap,
        "lambda_compute": float(args.lambda_compute),
        "group_size": len(grid),
        "n_scenes": len(rows_out),
        "n_boot": int(args.n_boot),
        "best_k_distribution": dict(sorted(best_k_counts.items())),
        "mean_reward": round(statistics.mean(all_rewards), 6) if all_rewards else 0.0,
    }
    stats_path = out_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote counterfactual GRPO JSONL (%d rows, G=%d) -> %s | best_k=%s",
                len(rows_out), len(grid), out_path, sorted(best_k_counts.items()))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Jev VLM Offline GRPO sampler & evaluator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--model", default=DEFAULT_JEV_MODEL)
    s.add_argument("--adapter-path", default=None)
    s.add_argument("--rollout-bank", required=True)
    s.add_argument("--split", default="orchestrator_train")
    s.add_argument("--k-cap", type=int, required=True)
    s.add_argument("--lambda-compute", type=float, required=True)
    s.add_argument("--route-arm", default="route_sigma_0.30")
    s.add_argument("--group-size", type=int, default=8)
    s.add_argument("--temperature", type=float, default=0.95)
    s.add_argument("--max-new-tokens", type=int, default=96)
    s.add_argument("--image-size", type=int, default=DEFAULT_JEV_IMAGE_SIZE)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--dataset-dir", default=None)
    s.add_argument("--dataset-archive", default=None)
    s.add_argument("--dataset-cache-dir", default="/tmp/dataset_cache")
    s.add_argument("--image-cache-dir", default="/tmp/jev_images")
    s.add_argument("--download-hf-dataset", action="store_true")
    s.add_argument("--output-jsonl", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--label", required=True)
    e.add_argument("--model", default=DEFAULT_JEV_MODEL)
    e.add_argument("--adapter-path", default=None)
    e.add_argument("--rollout-bank", required=True)
    e.add_argument("--splits", default=",".join(EVAL_SPLITS))
    e.add_argument("--seeds", default="0,1,2")
    e.add_argument("--k-cap", type=int, required=True)
    e.add_argument("--lambda-compute", type=float, required=True)
    e.add_argument("--route-arm", default="route_sigma_0.30")
    e.add_argument("--eval-temperature", type=float, default=0.0)
    e.add_argument("--max-new-tokens", type=int, default=96)
    e.add_argument("--image-size", type=int, default=DEFAULT_JEV_IMAGE_SIZE)
    e.add_argument("--dataset-dir", default=None)
    e.add_argument("--dataset-archive", default=None)
    e.add_argument("--dataset-cache-dir", default="/tmp/dataset_cache")
    e.add_argument("--image-cache-dir", default="/tmp/jev_images")
    e.add_argument("--download-hf-dataset", action="store_true")
    e.add_argument("--output-dir", required=True)

    c = sub.add_parser("calibrate")
    c.add_argument("--rollout-bank", required=True)
    c.add_argument("--split", default="orchestrator_dev_val")
    c.add_argument("--route-arm", default="route_sigma_0.30")

    m = sub.add_parser("merge-grpo")
    m.add_argument("--inputs", nargs="+", required=True)
    m.add_argument("--output-jsonl", required=True)

    cf = sub.add_parser("build-counterfactual")
    cf.add_argument("--rollout-bank", required=True)
    cf.add_argument("--base-rollout-jsonl", default=None)
    cf.add_argument("--split", default="orchestrator_train")
    cf.add_argument("--k-cap", type=int, required=True)
    cf.add_argument("--lambda-compute", type=float, required=True)
    cf.add_argument("--route-arm", default="route_sigma_0.30")
    cf.add_argument("--n-boot", type=int, default=128)
    cf.add_argument("--image-size", type=int, default=DEFAULT_JEV_IMAGE_SIZE)
    cf.add_argument("--seed", type=int, default=42)
    cf.add_argument("--dataset-dir", default=None)
    cf.add_argument("--dataset-archive", default=None)
    cf.add_argument("--dataset-cache-dir", default="/tmp/dataset_cache")
    cf.add_argument("--image-cache-dir", default="/tmp/jev_images")
    cf.add_argument("--download-hf-dataset", action="store_true")
    cf.add_argument("--output-jsonl", required=True)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.cmd == "sample":
        cmd_sample(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "calibrate":
        cmd_calibrate(args)
    elif args.cmd == "merge-grpo":
        cmd_merge_grpo(args)
    elif args.cmd == "build-counterfactual":
        cmd_build_counterfactual(args)


if __name__ == "__main__":
    main()
