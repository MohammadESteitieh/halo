"""Occlusion-stratified mixed 2D+3D dataset streamer, overlap guard, and Halo JSONL builder."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import statistics
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from competition.temp_alloc.halo_env import dataset_builder

logger = logging.getLogger(__name__)

FORBIDDEN_IMAGE_COLUMNS = frozenset({"image", "images", "pixel_values"})
DEFAULT_KUBRI_SHARDS = (
    "shards/train/train-000001.tar",
    "shards/train/train-000002.tar",
    "shards/train/train-000003.tar",
    "shards/train/train-000004.tar",
    "shards/train/train-000000.tar",
)
KUBRI_HF_RESOLVE_BASE = "https://huggingface.co/datasets/liuchang666/KubriCount/resolve/main"
DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
DEFAULT_SHARD_MAX_BYTES = 320 * 1024 * 1024

STRATEGIES = (
    "volumetric_cot",
    "packing_geometry_cot",
    "grid_subcount",
    "verify_recount",
    "direct",
)

ALL_NINE_SPLITS = (
    "halo_train",
    "dev_pilot",
    "dev_val",
    "confirmatory",
    "ood_transfer",
    "kubri_train",
    "kubri_dev_pilot",
    "kubri_dev_val",
    "kubricount_transfer",
)


@dataclass(frozen=True)
class OrchestratorDatasetsSummary:
    """Summary of built Phase 5 mixed 2D+3D Halo JSONL datasets."""

    output_paths: dict[str, Path]
    split_counts: dict[str, int]
    domain_fallbacks: dict[str, float]
    overlap_report: dict[str, Any]


class HttpRangeReader(io.RawIOBase):
    """Sequential reader fetching fixed HTTP Range chunks up to a hard byte budget."""

    def __init__(self, url: str, *, chunk_bytes: int = DEFAULT_CHUNK_BYTES, max_bytes: int = DEFAULT_SHARD_MAX_BYTES) -> None:
        super().__init__()
        self.url = url
        self.chunk_bytes = int(chunk_bytes)
        self.max_bytes = int(max_bytes)
        self.pos = 0
        self.total_downloaded = 0
        self._buf = b""
        self._buf_start = 0

    def readable(self) -> bool:
        return True

    def _fetch_next_chunk(self) -> bool:
        if self.pos >= self.max_bytes:
            return False
        end = min(self.pos + self.chunk_bytes - 1, self.max_bytes - 1)
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={self.pos}-{end}",
                "User-Agent": "halo-temp-alloc-phase5/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not data:
            return False
        self._buf_start = self.pos
        self._buf = data
        self.total_downloaded += len(data)
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.closed:
            raise ValueError("read of closed stream")
        view = memoryview(b)
        n = len(view)
        if n == 0:
            return 0
        out = 0
        while out < n and self.pos < self.max_bytes:
            rel = self.pos - self._buf_start
            if rel < 0 or rel >= len(self._buf):
                if not self._fetch_next_chunk():
                    break
                rel = self.pos - self._buf_start
            avail = len(self._buf) - rel
            if avail <= 0:
                break
            take = min(avail, n - out)
            view[out : out + take] = self._buf[rel : rel + take]
            self.pos += take
            out += take
        return out


def classify_physical_occlusion(visible_count: int, total_actual: int) -> str:
    """Classify physical 2D/3D visibility ratio into ``low``, ``medium``, or ``high`` occlusion."""
    ratio = float(visible_count) / float(max(total_actual, 1))
    if ratio >= 0.75:
        return "low"
    if ratio >= 0.50:
        return "medium"
    return "high"


def is_hard_kubri_scene(visible_count: int, total_actual: int) -> bool:
    """Return True if a KubriCount scene exhibits medium/high physical occlusion or dense crowding (>=40)."""
    ratio = float(visible_count) / float(max(total_actual, 1))
    return ratio < 0.75 or visible_count >= 40


def build_target_description(domain: str, category: str | None = None) -> str:
    """Return a clean, ground-truth-free description of what must be counted."""
    if domain == "jar_3d":
        return "jelly beans inside the transparent jar (including hidden interior beans behind the visible surface)"
    clean_cat = (category or "object").strip().replace("_", " ")
    if not clean_cat:
        clean_cat = "object"
    return f"visible {clean_cat} instances in this image (including partially occluded ones)"


def format_orchestrator_prompt(
    *,
    scene_id: str,
    domain: str,
    target_description: str,
    max_vlm_calls: int = 5,
    t_cap: float = 0.8,
) -> str:
    """Format the Turn 1 user prompt for the counting orchestrator without leaking truth or regime labels."""
    del domain  # Explicitly unused in prompt text so regime labels never act as shortcut cues.
    strat_list = "|".join(STRATEGIES)
    return (
        f"Counting task for scene {scene_id}.\n"
        f"Target to count: {target_description}.\n"
        f"Budget: up to {max_vlm_calls} frozen VLM queries (T in [0.0, {t_cap:.1f}]), then finalize an integer count.\n"
        f'Turn 1 must query the VLM: output ONLY {{"action": "query", "strategy": "<{strat_list}>", '
        f'"temperature": <float in [0.0, {t_cap:.1f}]>}}.'
    )


def _extract_true_count(row: Mapping[str, Any]) -> int:
    val = row.get("true_count")
    if val is None:
        val = row.get("retained_count")
    if val is None or isinstance(val, bool):
        raise ValueError(f"Manifest row for scene_id={row.get('scene_id')!r} missing true_count")
    count = int(val)
    if count < 1:
        raise ValueError(f"Manifest row for scene_id={row.get('scene_id')!r} has non-positive count {count}")
    return count


def compute_domain_fallbacks(
    *,
    halo_train_rows: Sequence[Mapping[str, Any]],
    kubri_train_rows: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Compute strictly training-only geometric-median fallbacks for ``jar_3d`` and ``kubri_2d``."""
    jar_counts = [_extract_true_count(r) for r in halo_train_rows]
    kubri_counts = [_extract_true_count(r) for r in kubri_train_rows]
    if not jar_counts:
        raise ValueError("halo_train_rows must be non-empty to compute jar_3d training fallback")
    if not kubri_counts:
        raise ValueError("kubri_train_rows must be non-empty to compute kubri_2d training fallback")
    return {
        "jar_3d": float(10.0 ** statistics.median(math.log10(float(c)) for c in jar_counts)),
        "kubri_2d": float(10.0 ** statistics.median(math.log10(float(c)) for c in kubri_counts)),
    }


def verify_global_zero_overlap(
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Assert zero ``scene_id``, ``source_scene``, and ``image_sha256`` overlap across all splits."""
    seen_scenes: dict[str, str] = {}
    seen_sources: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    split_counts: dict[str, int] = {}

    for split_name, rows in sorted(rows_by_split.items()):
        split_counts[split_name] = len(rows)
        local_ids: set[str] = set()
        for row in rows:
            sid = str(row.get("scene_id") or "").strip()
            if not sid:
                raise ValueError(f"Split {split_name!r} has row missing scene_id")
            if sid in local_ids:
                raise ValueError(f"Duplicate scene_id {sid!r} inside split {split_name!r}")
            local_ids.add(sid)
            if sid in seen_scenes:
                raise ValueError(
                    f"Data leakage: scene_id {sid!r} in both {seen_scenes[sid]!r} and {split_name!r}"
                )
            seen_scenes[sid] = split_name

            src = str(row.get("source_scene") or "").strip()
            if src:
                if src in seen_sources and seen_sources[src] != split_name:
                    raise ValueError(
                        f"Data leakage: source_scene {src!r} in both {seen_sources[src]!r} and {split_name!r}"
                    )
                seen_sources[src] = split_name

            sha = str(row.get("image_sha256") or "").strip()
            if sha:
                if sha in seen_hashes and seen_hashes[sha] != split_name:
                    raise ValueError(
                        f"Data leakage: image_sha256 {sha!r} in both {seen_hashes[sha]!r} and {split_name!r}"
                    )
                seen_hashes[sha] = split_name

    return {
        "splits_checked": split_counts,
        "unique_scene_ids": len(seen_scenes),
        "unique_source_scenes": len(seen_sources),
        "unique_image_sha256": len(seen_hashes),
        "zero_overlap": True,
    }


def _stream_level1_candidates_from_shard(
    shard_rel_path: str,
    *,
    excluded_sources: set[str],
    max_candidates: int,
    max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
) -> list[dict[str, Any]]:
    url = f"{KUBRI_HF_RESOLVE_BASE}/{shard_rel_path.lstrip('/')}"
    t0 = time.perf_counter()
    reader = HttpRangeReader(url, chunk_bytes=DEFAULT_CHUNK_BYTES, max_bytes=max_bytes)
    pending: dict[str, dict[str, bytes]] = {}
    candidates: list[dict[str, Any]] = []
    current_scene: str | None = None

    def try_finalize(scene_dir: str) -> None:
        files = pending.pop(scene_dir, None)
        if not files or "metadata.json" not in files:
            return
        if scene_dir in excluded_sources:
            return
        img_bytes = files.get("edited_00000.png") or files.get("rgba_00000.png")
        used_edited = "edited_00000.png" in files
        if not img_bytes:
            return
        meta = json.loads(files["metadata.json"].decode("utf-8"))
        level_info = meta.get("level_specific_info") or {}
        cinfo = meta.get("counting_info") or {}
        if level_info.get("level") != 1 or cinfo.get("is_single_type") is not True:
            return
        total_visible = cinfo.get("total_visible")
        total_actual = cinfo.get("total_actual")
        if total_visible is None or total_actual is None:
            return
        vis_int = int(total_visible)
        act_int = int(total_actual)
        if vis_int < 5 or act_int < vis_int:
            return
        cat = level_info.get("category")
        if not isinstance(cat, str) or not cat.strip():
            groups = meta.get("groups") or []
            if groups and isinstance(groups[0], dict):
                cat = groups[0].get("category")
        if not isinstance(cat, str) or not cat.strip():
            return
        clean_cat = cat.strip().replace("_", " ")
        candidates.append(
            {
                "source_scene": scene_dir,
                "shard": shard_rel_path,
                "category": clean_cat,
                "true_count": vis_int,
                "visible_count": vis_int,
                "total_actual": act_int,
                "vis_ratio": float(vis_int) / float(max(act_int, 1)),
                "occlusion_regime": classify_physical_occlusion(vis_int, act_int),
                "hard_scene": is_hard_kubri_scene(vis_int, act_int),
                "used_edited_png": used_edited,
                "raw_png": img_bytes,
            }
        )

    try:
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                if not name.startswith("train/level1/"):
                    continue
                parts = name.split("/")
                if len(parts) < 5:
                    continue
                scene_dir = "/".join(parts[:-1])
                fname = parts[-1]
                if current_scene is not None and scene_dir != current_scene:
                    try_finalize(current_scene)
                    if len(candidates) >= max_candidates:
                        break
                current_scene = scene_dir
                if fname not in {"metadata.json", "edited_00000.png", "rgba_00000.png"}:
                    continue
                if fname == "rgba_00000.png" and "edited_00000.png" in pending.get(scene_dir, {}):
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                pending.setdefault(scene_dir, {})[fname] = extracted.read()
    except (tarfile.ReadError, EOFError):
        pass

    if len(candidates) < max_candidates and current_scene is not None and current_scene in pending:
        try_finalize(current_scene)

    logger.info(
        "Streamed %d level1 candidates from %s (%.1f MB in %.1fs)",
        len(candidates),
        shard_rel_path,
        reader.total_downloaded / (1024 * 1024),
        time.perf_counter() - t0,
    )
    return candidates[:max_candidates]


def _encode_768_rgb_png(raw_png: bytes) -> tuple[bytes, str]:
    with Image.open(io.BytesIO(raw_png)) as im:
        rgb = im.convert("RGB").resize((768, 768), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        png_bytes = buf.getvalue()
    return png_bytes, hashlib.sha256(png_bytes).hexdigest()


def select_occlusion_stratified_kubri_splits(
    candidates: Sequence[Mapping[str, Any]],
    *,
    train_count: int = 120,
    val_count: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically select unbiased ``kubri_train`` and ``kubri_dev_val`` from natural ``train/level1``."""
    total_needed = train_count + val_count
    if len(candidates) < total_needed:
        raise RuntimeError(f"Insufficient KubriCount candidates: {len(candidates)} < {total_needed}")

    # Deduplicate by source_scene cleanly.
    by_src: dict[str, dict[str, Any]] = {}
    for c in candidates:
        src = str(c["source_scene"])
        if src not in by_src:
            by_src[src] = dict(c)

    # Neutral category-diverse round-robin ordered strictly by source_scene (no count or occlusion bias).
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sorted(by_src.values(), key=lambda r: str(r["source_scene"])):
        by_cat[str(item["category"])].append(item)

    chosen: list[dict[str, Any]] = []
    cat_names = sorted(by_cat)
    depth = 0
    while len(chosen) < total_needed:
        added_any = False
        for cat in cat_names:
            bucket = by_cat[cat]
            if depth < len(bucket):
                chosen.append(bucket[depth])
                added_any = True
                if len(chosen) >= total_needed:
                    break
        if not added_any:
            break
        depth += 1

    if len(chosen) < total_needed:
        raise RuntimeError(f"Insufficient deduplicated KubriCount candidates: {len(chosen)} < {total_needed}")

    # Sort jointly by (true_count, vis_ratio, source_scene) so val and train span matched count/visibility quantiles.
    chosen.sort(key=lambda c: (int(c["true_count"]), float(c["vis_ratio"]), str(c["source_scene"])))

    val_indices: set[int] = set()
    for i in range(val_count):
        pos = round((i + 0.5) * len(chosen) / val_count) - 1
        pos = min(max(pos, 0), len(chosen) - 1)
        while pos in val_indices and pos + 1 < len(chosen):
            pos += 1
        while pos in val_indices and pos - 1 >= 0:
            pos -= 1
        val_indices.add(pos)

    val_rows = [chosen[i] for i in range(len(chosen)) if i in val_indices]
    train_rows = [chosen[i] for i in range(len(chosen)) if i not in val_indices]

    assert len(train_rows) == train_count
    assert len(val_rows) == val_count

    train_rows.sort(key=lambda c: c["source_scene"])
    val_rows.sort(key=lambda c: c["source_scene"])
    return train_rows, val_rows


def stream_and_materialize_kubri_splits(
    *,
    out_root: Path,
    excluded_sources: set[str],
    excluded_hashes: set[str],
    train_count: int = 120,
    val_count: int = 20,
    shards: Sequence[str] = DEFAULT_KUBRI_SHARDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream KubriCount level-1 shards and save ``kubri_train`` and ``kubri_dev_val`` PNGs + manifests."""
    pool: list[dict[str, Any]] = []
    seen_src = set(excluded_sources)
    per_shard_target = 90
    for shard in shards:
        shard_cands = _stream_level1_candidates_from_shard(
            shard,
            excluded_sources=seen_src,
            max_candidates=per_shard_target,
        )
        for cand in shard_cands:
            seen_src.add(cand["source_scene"])
            pool.append(cand)
        if len(pool) >= (train_count + val_count) * 2:
            break

    # Encode first so SHA-256 can also exclude any collision before final split.
    deduped_pool: list[dict[str, Any]] = []
    seen_sha = set(excluded_hashes)
    for cand in pool:
        png_bytes, sha = _encode_768_rgb_png(cand["raw_png"])
        if sha in seen_sha:
            continue
        seen_sha.add(sha)
        entry = {k: v for k, v in cand.items() if k != "raw_png"}
        entry["png_bytes"] = png_bytes
        entry["image_sha256"] = sha
        deduped_pool.append(entry)

    train_sel, val_sel = select_occlusion_stratified_kubri_splits(
        deduped_pool, train_count=train_count, val_count=val_count
    )

    materialized: dict[str, list[dict[str, Any]]] = {}
    for split_name, sel, prefix in (
        ("kubri_train", train_sel, "kubri_train"),
        ("kubri_dev_val", val_sel, "kubri_val"),
    ):
        split_dir = out_root / split_name
        img_dir = split_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(sel):
            rel_img = f"images/{item['image_sha256'][:16]}.png"
            (split_dir / rel_img).write_bytes(item["png_bytes"])
            prompt = (
                f"Estimate the total number of visible {item['category']} instances in this image, "
                "including partially occluded ones. Return one positive integer and nothing else."
            )
            rows.append(
                {
                    "scene_id": f"{prefix}_{idx:03d}",
                    "split": split_name,
                    "domain": "kubri_2d",
                    "source_split": "train",
                    "source_scene": item["source_scene"],
                    "shard": item["shard"],
                    "used_edited_png": item["used_edited_png"],
                    "category": item["category"],
                    "image_path": rel_img,
                    "image_sha256": item["image_sha256"],
                    "width": 768,
                    "height": 768,
                    "true_count": int(item["true_count"]),
                    "visible_count": int(item["visible_count"]),
                    "total_actual": int(item["total_actual"]),
                    "vis_ratio": round(float(item["vis_ratio"]), 6),
                    "occlusion_regime": item["occlusion_regime"],
                    "hard_scene": bool(item["hard_scene"]),
                    "prompt": prompt,
                }
            )
        (split_dir / "private_scene_manifest.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        materialized[split_name] = rows

    return materialized["kubri_train"], materialized["kubri_dev_val"]


def _resolve_split_image_path(split_root: Path, raw_image_path: str) -> str:
    raw = str(raw_image_path).strip()
    if not raw:
        raise ValueError(f"Empty image_path under {split_root}")
    p = Path(raw)
    if p.is_absolute():
        if p.is_file():
            return str(p)
        cand = split_root / "images" / p.name
        if cand.is_file():
            return str(cand.resolve())
        return str(p)
    return str((split_root.resolve() / PurePosixPath(raw)).resolve())


def _to_orchestrator_record(
    raw_row: Mapping[str, Any],
    *,
    domain: str,
    image_root: Path,
    fallback_count: float,
    max_vlm_calls: int,
    t_cap: float,
) -> dict[str, Any]:
    scene_id = str(raw_row["scene_id"]).strip()
    true_count = _extract_true_count(raw_row)
    category = raw_row.get("category") if domain == "kubri_2d" else None
    target_description = build_target_description(domain, category)
    record = {
        "prompt": format_orchestrator_prompt(
            scene_id=scene_id,
            domain=domain,
            target_description=target_description,
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        ),
        "answer": str(true_count),
        "scene_id": scene_id,
        "image_path": _resolve_split_image_path(image_root, str(raw_row["image_path"])),
        "fallback_count": float(fallback_count),
        "domain": domain,
        "target_description": target_description,
    }
    bad_cols = sorted(FORBIDDEN_IMAGE_COLUMNS & set(record))
    if bad_cols:
        raise AssertionError(f"Forbidden image columns {bad_cols} in record {scene_id}")
    return record


def build_orchestrator_datasets(
    *,
    benchmark_dir: Path,
    kubri_train_dir: Path,
    kubri_dev_val_dir: Path,
    kubricount_transfer_dir: Path,
    output_dir: Path,
    kubri_dev_pilot_manifest: Path | None = None,
    t_cap: float = 0.8,
    max_vlm_calls: int = 5,
    strict_counts: bool = True,
) -> OrchestratorDatasetsSummary:
    """Build zero-leakage Phase 5 text-only JSONLs across all train, val, and test splits."""
    bench_manifest = benchmark_dir / "private_scene_manifest.jsonl"
    bench_rows = dataset_builder.load_manifest_rows(bench_manifest)
    kubri_train_rows = dataset_builder.load_manifest_rows(kubri_train_dir / "private_scene_manifest.jsonl")
    kubri_val_rows = dataset_builder.load_manifest_rows(kubri_dev_val_dir / "private_scene_manifest.jsonl")
    kubri_transfer_rows = dataset_builder.load_manifest_rows(
        kubricount_transfer_dir / "private_scene_manifest.jsonl"
    )

    rows_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in bench_rows:
        sp = str(row.get("split") or "").strip()
        if sp:
            rows_by_split[sp].append(row)
    rows_by_split["kubri_train"] = kubri_train_rows
    rows_by_split["kubri_dev_val"] = kubri_val_rows
    rows_by_split["kubricount_transfer"] = kubri_transfer_rows
    if kubri_dev_pilot_manifest is not None and kubri_dev_pilot_manifest.is_file():
        rows_by_split["kubri_dev_pilot"] = dataset_builder.load_manifest_rows(kubri_dev_pilot_manifest)

    overlap_report = verify_global_zero_overlap(rows_by_split)

    halo_train = rows_by_split["halo_train"]
    dev_val = rows_by_split["dev_val"]
    confirmatory = rows_by_split["confirmatory"]
    ood_transfer = rows_by_split["ood_transfer"]

    if strict_counts:
        expected = {
            "halo_train": 120,
            "dev_val": 30,
            "confirmatory": 100,
            "ood_transfer": 40,
            "kubri_train": 120,
            "kubri_dev_val": 20,
            "kubricount_transfer": 50,
        }
        bad = {k: (len(rows_by_split[k]), v) for k, v in expected.items() if len(rows_by_split[k]) != v}
        if bad:
            raise ValueError(f"Unexpected Phase 5 split counts (got, expected): {bad}")

    domain_fallbacks = compute_domain_fallbacks(
        halo_train_rows=halo_train,
        kubri_train_rows=kubri_train_rows,
    )

    jar_train_recs = [
        _to_orchestrator_record(
            r,
            domain="jar_3d",
            image_root=benchmark_dir,
            fallback_count=domain_fallbacks["jar_3d"],
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        )
        for r in sorted(halo_train, key=lambda x: str(x["scene_id"]))
    ]
    kub_train_recs = [
        _to_orchestrator_record(
            r,
            domain="kubri_2d",
            image_root=kubri_train_dir,
            fallback_count=domain_fallbacks["kubri_2d"],
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        )
        for r in sorted(kubri_train_rows, key=lambda x: str(x["scene_id"]))
    ]

    # Deterministically interleave jar and kubri training episodes 1:1.
    mixed_train_recs: list[dict[str, Any]] = []
    max_len = max(len(jar_train_recs), len(kub_train_recs))
    for i in range(max_len):
        if i < len(jar_train_recs):
            mixed_train_recs.append(jar_train_recs[i])
        if i < len(kub_train_recs):
            mixed_train_recs.append(kub_train_recs[i])

    jar_val_recs = [
        _to_orchestrator_record(
            r,
            domain="jar_3d",
            image_root=benchmark_dir,
            fallback_count=domain_fallbacks["jar_3d"],
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        )
        for r in sorted(dev_val, key=lambda x: str(x["scene_id"]))
    ]
    kub_val_recs = [
        _to_orchestrator_record(
            r,
            domain="kubri_2d",
            image_root=kubri_dev_val_dir,
            fallback_count=domain_fallbacks["kubri_2d"],
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        )
        for r in sorted(kubri_val_rows, key=lambda x: str(x["scene_id"]))
    ]
    mixed_val_recs = jar_val_recs + kub_val_recs

    conf_recs = [
        _to_orchestrator_record(
            r,
            domain="jar_3d",
            image_root=benchmark_dir,
            fallback_count=domain_fallbacks["jar_3d"],
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        )
        for r in sorted(confirmatory, key=lambda x: str(x["scene_id"]))
    ]
    ood_recs = [
        _to_orchestrator_record(
            r,
            domain="jar_3d",
            image_root=benchmark_dir,
            fallback_count=domain_fallbacks["jar_3d"],
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        )
        for r in sorted(ood_transfer, key=lambda x: str(x["scene_id"]))
    ]
    kub_eval_recs = [
        _to_orchestrator_record(
            r,
            domain="kubri_2d",
            image_root=kubricount_transfer_dir,
            fallback_count=domain_fallbacks["kubri_2d"],
            max_vlm_calls=max_vlm_calls,
            t_cap=t_cap,
        )
        for r in sorted(kubri_transfer_rows, key=lambda x: str(x["scene_id"]))
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    datasets_map = {
        "orchestrator_train": mixed_train_recs,
        "halo_train": jar_train_recs,
        "kubri_train": kub_train_recs,
        "orchestrator_dev_val": mixed_val_recs,
        "confirmatory": conf_recs,
        "ood_transfer": ood_recs,
        "kubricount_transfer": kub_eval_recs,
    }
    output_paths: dict[str, Path] = {}
    split_counts: dict[str, int] = {}
    for name, recs in datasets_map.items():
        p = output_dir / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        output_paths[name] = p
        split_counts[name] = len(recs)

    (output_dir / "overlap_audit.json").write_text(
        json.dumps(
            {
                "overlap_report": overlap_report,
                "domain_fallbacks": domain_fallbacks,
                "split_counts": split_counts,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return OrchestratorDatasetsSummary(
        output_paths=output_paths,
        split_counts=split_counts,
        domain_fallbacks=domain_fallbacks,
        overlap_report=overlap_report,
    )


def build_and_verify_from_cli(args: argparse.Namespace) -> None:
    if args.stream_kubri_out is not None:
        excluded_sources: set[str] = set()
        excluded_hashes: set[str] = set()
        for mpath in (
            args.benchmark_dir / "private_scene_manifest.jsonl",
            args.kubricount_transfer_dir / "private_scene_manifest.jsonl",
            args.kubri_dev_pilot_manifest,
        ):
            if mpath is not None and mpath.is_file():
                for row in dataset_builder.load_manifest_rows(mpath):
                    src = str(row.get("source_scene") or "").strip()
                    sha = str(row.get("image_sha256") or "").strip()
                    if src:
                        excluded_sources.add(src)
                    if sha:
                        excluded_hashes.add(sha)
        train_rows, val_rows = stream_and_materialize_kubri_splits(
            out_root=args.stream_kubri_out,
            excluded_sources=excluded_sources,
            excluded_hashes=excluded_hashes,
            train_count=args.kubri_train_count,
            val_count=args.kubri_val_count,
        )
        occ_tr = Counter(r["occlusion_regime"] for r in train_rows)
        occ_va = Counter(r["occlusion_regime"] for r in val_rows)
        logger.info(
            "Materialized kubri_train (n=%d, occ=%s, hard=%.1f%%) and kubri_dev_val (n=%d, occ=%s, hard=%.1f%%)",
            len(train_rows),
            dict(occ_tr),
            100.0 * sum(1 for r in train_rows if r["hard_scene"]) / len(train_rows),
            len(val_rows),
            dict(occ_va),
            100.0 * sum(1 for r in val_rows if r["hard_scene"]) / len(val_rows),
        )
        kubri_train_dir = args.stream_kubri_out / "kubri_train"
        kubri_val_dir = args.stream_kubri_out / "kubri_dev_val"
    else:
        if args.kubri_train_dir is None or args.kubri_dev_val_dir is None:
            raise ValueError("Specify either --stream-kubri-out or both --kubri-train-dir and --kubri-dev-val-dir")
        kubri_train_dir = args.kubri_train_dir
        kubri_val_dir = args.kubri_dev_val_dir

    summary = build_orchestrator_datasets(
        benchmark_dir=args.benchmark_dir,
        kubri_train_dir=kubri_train_dir,
        kubri_dev_val_dir=kubri_val_dir,
        kubricount_transfer_dir=args.kubricount_transfer_dir,
        output_dir=args.output_dir,
        kubri_dev_pilot_manifest=args.kubri_dev_pilot_manifest,
        t_cap=args.t_cap,
        max_vlm_calls=args.max_vlm_calls,
        strict_counts=not args.allow_partial,
    )
    logger.info(
        "Built Phase 5 datasets: counts=%s, domain_fallbacks=%s, overlap=%s",
        summary.split_counts,
        summary.domain_fallbacks,
        summary.overlap_report,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Phase 5 mixed 2D+3D orchestrator datasets with zero overlap")
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--kubricount-transfer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stream-kubri-out", type=Path, default=None)
    parser.add_argument("--kubri-train-dir", type=Path, default=None)
    parser.add_argument("--kubri-dev-val-dir", type=Path, default=None)
    parser.add_argument("--kubri-dev-pilot-manifest", type=Path, default=None)
    parser.add_argument("--kubri-train-count", type=int, default=120)
    parser.add_argument("--kubri-val-count", type=int, default=20)
    parser.add_argument("--t-cap", type=float, default=0.8)
    parser.add_argument("--max-vlm-calls", type=int, default=5)
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    build_and_verify_from_cli(args)


if __name__ == "__main__":
    main()
