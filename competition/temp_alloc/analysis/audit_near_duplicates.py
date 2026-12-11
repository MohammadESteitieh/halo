"""Zero-overlap, metadata-hygiene, and perceptual near-duplicate audit across all 520 scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

TRAIN_SPLITS = {"halo_train", "kubri_train"}
DEV_SPLITS = {"preflight", "dev_pilot", "dev_val", "kubri_dev_val"}
HELD_OUT_SPLITS = {"confirmatory", "ood_transfer", "kubricount_transfer"}

PNG_FORBIDDEN_CHUNKS = {b"tEXt", b"iTXt", b"zTXt", b"eXIf"}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _png_forbidden_chunks(path: Path) -> list[str]:
    """Scan raw PNG chunks for text or EXIF metadata without decoding pixels."""
    found: list[str] = []
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return ["NOT_PNG"]
    pos = 8
    while pos + 8 <= len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        chunk_type = data[pos + 4 : pos + 8]
        if chunk_type in PNG_FORBIDDEN_CHUNKS:
            found.append(chunk_type.decode("ascii", errors="replace"))
        pos += 12 + length
        if chunk_type == b"IEND":
            break
    return found


def compute_dhash64(image: Image.Image) -> int:
    """Compute a 64-bit horizontal gradient perceptual hash (9x8 grayscale)."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.reshape(-1):
        bits = (bits << 1) | int(bit)
    return bits


def compute_ahash64(image: Image.Image) -> int:
    """Compute a 64-bit average perceptual hash (8x8 grayscale)."""
    gray = image.convert("L").resize((8, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    mean = float(arr.mean())
    bits = 0
    for bit in (arr >= mean).reshape(-1):
        bits = (bits << 1) | int(bit)
    return bits


def compute_rgb16_unit(image: Image.Image) -> np.ndarray:
    """Compute a zero-mean unit-norm 16x16x3 RGB descriptor for pixel-space similarity."""
    thumb = image.convert("RGB").resize((16, 16), Image.Resampling.LANCZOS)
    vec = np.asarray(thumb, dtype=np.float32).reshape(-1)
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec


def compute_center_crop32_unit(image: Image.Image) -> np.ndarray:
    """Compute a zero-mean unit-norm 32x32x3 RGB descriptor over the central region [256:640, 224:544]."""
    w, h = image.size
    box = (int(w * 224 / 768), int(h * 256 / 768), int(w * 544 / 768), int(h * 640 / 768))
    crop = image.convert("RGB").crop(box).resize((32, 32), Image.Resampling.LANCZOS)
    vec = np.asarray(crop, dtype=np.float32).reshape(-1)
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec


def hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_all_scenes(
    benchmark_dir: Path,
    kubri_train_dir: Path,
    kubri_dev_val_dir: Path,
    kubricount_transfer_dir: Path,
) -> list[dict[str, Any]]:
    sources = [
        (benchmark_dir, "jar_3d"),
        (kubri_train_dir, "kubri_2d"),
        (kubri_dev_val_dir, "kubri_2d"),
        (kubricount_transfer_dir, "kubri_2d"),
    ]
    records: list[dict[str, Any]] = []
    for root, default_domain in sources:
        manifest_path = root / "private_scene_manifest.jsonl"
        for row in _read_jsonl(manifest_path):
            img_path = root / row["image_path"]
            records.append(
                {
                    "scene_id": str(row["scene_id"]),
                    "split": str(row["split"]),
                    "domain": str(row.get("domain", default_domain)),
                    "source_split": row.get("source_split"),
                    "source_scene": row.get("source_scene"),
                    "blender_seed": row.get("seed"),
                    "category": row.get("category") or row.get("jar_shape"),
                    "true_count": int(row["true_count"]),
                    "manifest_sha256": str(row["image_sha256"]),
                    "image_path": str(img_path),
                }
            )
    return records


def audit_dataset(
    benchmark_dir: Path,
    kubri_train_dir: Path,
    kubri_dev_val_dir: Path,
    kubricount_transfer_dir: Path,
    dhash_threshold: int = 5,
    cosine_threshold: float = 0.99,
) -> dict[str, Any]:
    scenes = load_all_scenes(
        benchmark_dir=benchmark_dir,
        kubri_train_dir=kubri_train_dir,
        kubri_dev_val_dir=kubri_dev_val_dir,
        kubricount_transfer_dir=kubricount_transfer_dir,
    )
    n = len(scenes)
    dhashes: list[int] = []
    ahashes: list[int] = []
    rgb_vecs = np.zeros((n, 16 * 16 * 3), dtype=np.float32)
    center_vecs = np.zeros((n, 32 * 32 * 3), dtype=np.float32)

    sha_mismatches: list[str] = []
    metadata_leaks: list[dict[str, Any]] = []
    size_mismatches: list[dict[str, Any]] = []
    disk_sha256: list[str] = []

    for idx, rec in enumerate(scenes):
        img_path = Path(rec["image_path"])
        actual_sha = _sha256_file(img_path)
        disk_sha256.append(actual_sha)
        if actual_sha != rec["manifest_sha256"]:
            sha_mismatches.append(rec["scene_id"])

        bad_chunks = _png_forbidden_chunks(img_path)
        if bad_chunks:
            metadata_leaks.append({"scene_id": rec["scene_id"], "chunks": bad_chunks})

        with Image.open(img_path) as img:
            if img.size != (768, 768) or img.mode != "RGB":
                size_mismatches.append(
                    {"scene_id": rec["scene_id"], "size": list(img.size), "mode": img.mode}
                )
            dhashes.append(compute_dhash64(img))
            ahashes.append(compute_ahash64(img))
            rgb_vecs[idx] = compute_rgb16_unit(img)
            center_vecs[idx] = compute_center_crop32_unit(img)

    # Exact identifier & provenance disjointness checks
    split_counts = dict(sorted(Counter(r["split"] for r in scenes).items()))
    scene_ids = [r["scene_id"] for r in scenes]
    blender_seeds = [r["blender_seed"] for r in scenes if r["blender_seed"] is not None]
    kubri_sources = [r["source_scene"] for r in scenes if r["source_scene"] is not None]
    kubri_source_splits_by_split: dict[str, dict[str, int]] = {}
    for split_name in sorted({r["split"] for r in scenes if r["domain"] == "kubri_2d"}):
        kubri_source_splits_by_split[split_name] = dict(
            sorted(Counter(r["source_split"] for r in scenes if r["split"] == split_name).items())
        )

    # Full pairwise cosine similarity matrices (520 x 520)
    cos_mat = rgb_vecs @ rgb_vecs.T
    center_cos_mat = center_vecs @ center_vecs.T

    def _pair_record(i: int, j: int, d_ham: int, a_ham: int, cos_val: float, c_cos: float) -> dict[str, Any]:
        return {
            "scene_a": scenes[i]["scene_id"],
            "split_a": scenes[i]["split"],
            "domain_a": scenes[i]["domain"],
            "category_a": scenes[i]["category"],
            "true_count_a": scenes[i]["true_count"],
            "scene_b": scenes[j]["scene_id"],
            "split_b": scenes[j]["split"],
            "domain_b": scenes[j]["domain"],
            "category_b": scenes[j]["category"],
            "true_count_b": scenes[j]["true_count"],
            "dhash_hamming": int(d_ham),
            "ahash_hamming": int(a_ham),
            "rgb16_cosine": round(float(cos_val), 6),
            "center32_cosine": round(float(c_cos), 6),
        }

    def _summarize_bucket(pairs: list[tuple[int, int]]) -> dict[str, Any]:
        if not pairs:
            return {"num_pairs": 0}
        d_dists = [hamming_distance64(dhashes[i], dhashes[j]) for i, j in pairs]
        a_dists = [hamming_distance64(ahashes[i], ahashes[j]) for i, j in pairs]
        cos_vals = [float(cos_mat[i, j]) for i, j in pairs]
        center_vals = [float(center_cos_mat[i, j]) for i, j in pairs]

        dhash_hits = [
            _pair_record(i, j, d, a, c, cc)
            for (i, j), d, a, c, cc in zip(pairs, d_dists, a_dists, cos_vals, center_vals, strict=True)
            if d <= dhash_threshold
        ]
        cos_hits = [
            _pair_record(i, j, d, a, c, cc)
            for (i, j), d, a, c, cc in zip(pairs, d_dists, a_dists, cos_vals, center_vals, strict=True)
            if c >= cosine_threshold
        ]
        center_hits = [
            _pair_record(i, j, d, a, c, cc)
            for (i, j), d, a, c, cc in zip(pairs, d_dists, a_dists, cos_vals, center_vals, strict=True)
            if cc >= cosine_threshold
        ]
        both_hits = [
            _pair_record(i, j, d, a, c, cc)
            for (i, j), d, a, c, cc in zip(pairs, d_dists, a_dists, cos_vals, center_vals, strict=True)
            if d <= dhash_threshold and cc >= cosine_threshold
        ]

        order_by_dhash = sorted(
            range(len(pairs)), key=lambda k: (d_dists[k], -center_vals[k])
        )[:5]
        order_by_center = sorted(
            range(len(pairs)), key=lambda k: (-center_vals[k], d_dists[k])
        )[:5]

        return {
            "num_pairs": len(pairs),
            "dhash_min_hamming": int(min(d_dists)),
            "dhash_p01_hamming": round(float(np.percentile(d_dists, 1)), 2),
            "dhash_median_hamming": round(float(np.median(d_dists)), 2),
            "ahash_min_hamming": int(min(a_dists)),
            "rgb16_cosine_max": round(float(max(cos_vals)), 6),
            "rgb16_cosine_p99": round(float(np.percentile(cos_vals, 99)), 6),
            "rgb16_cosine_median": round(float(np.median(cos_vals)), 6),
            "center32_cosine_max": round(float(max(center_vals)), 6),
            "center32_cosine_p99": round(float(np.percentile(center_vals, 99)), 6),
            "center32_cosine_median": round(float(np.median(center_vals)), 6),
            "dhash_near_dup_count": len(dhash_hits),
            "cosine_near_dup_count": len(cos_hits),
            "center32_near_dup_count": len(center_hits),
            "joint_near_dup_count": len(both_hits),
            "closest_by_dhash": [
                _pair_record(pairs[k][0], pairs[k][1], d_dists[k], a_dists[k], cos_vals[k], center_vals[k])
                for k in order_by_dhash
            ],
            "closest_by_center32_cosine": [
                _pair_record(pairs[k][0], pairs[k][1], d_dists[k], a_dists[k], cos_vals[k], center_vals[k])
                for k in order_by_center
            ],
        }

    all_cross_split: list[tuple[int, int]] = []
    train_vs_heldout: list[tuple[int, int]] = []
    train_vs_heldout_jars: list[tuple[int, int]] = []
    train_vs_heldout_kubri: list[tuple[int, int]] = []
    train_vs_dev: list[tuple[int, int]] = []

    for i in range(n):
        si, di = scenes[i]["split"], scenes[i]["domain"]
        for j in range(i + 1, n):
            sj, dj = scenes[j]["split"], scenes[j]["domain"]
            if si == sj:
                continue
            all_cross_split.append((i, j))
            is_train_held = (si in TRAIN_SPLITS and sj in HELD_OUT_SPLITS) or (
                sj in TRAIN_SPLITS and si in HELD_OUT_SPLITS
            )
            if is_train_held:
                train_vs_heldout.append((i, j))
                if di == "jar_3d" and dj == "jar_3d":
                    train_vs_heldout_jars.append((i, j))
                elif di == "kubri_2d" and dj == "kubri_2d":
                    train_vs_heldout_kubri.append((i, j))
            is_train_dev = (si in TRAIN_SPLITS and sj in DEV_SPLITS) or (
                sj in TRAIN_SPLITS and si in DEV_SPLITS
            )
            if is_train_dev:
                train_vs_dev.append((i, j))

    exact_checks = {
        "total_scenes": n,
        "split_counts": split_counts,
        "unique_scene_ids": len(set(scene_ids)),
        "unique_disk_sha256": len(set(disk_sha256)),
        "sha256_manifest_mismatches": len(sha_mismatches),
        "unique_blender_seeds": len(set(blender_seeds)),
        "total_blender_scenes": len(blender_seeds),
        "unique_kubricount_source_scenes": len(set(kubri_sources)),
        "total_kubricount_scenes": len(kubri_sources),
        "kubricount_source_splits_by_split": kubri_source_splits_by_split,
        "png_metadata_leak_count": len(metadata_leaks),
        "image_size_or_mode_mismatches": len(size_mismatches),
        "exact_zero_overlap_pass": bool(
            len(set(scene_ids)) == n
            and len(set(disk_sha256)) == n
            and len(sha_mismatches) == 0
            and len(set(blender_seeds)) == len(blender_seeds)
            and len(set(kubri_sources)) == len(kubri_sources)
            and len(metadata_leaks) == 0
            and len(size_mismatches) == 0
        ),
    }

    return {
        "thresholds": {
            "dhash_hamming_near_dup_le": dhash_threshold,
            "rgb16_cosine_near_dup_ge": cosine_threshold,
        },
        "exact_and_metadata_checks": exact_checks,
        "perceptual_cross_split_audit": {
            "all_cross_split_pairs": _summarize_bucket(all_cross_split),
            "train_vs_heldout_all": _summarize_bucket(train_vs_heldout),
            "train_vs_heldout_jar_3d": _summarize_bucket(train_vs_heldout_jars),
            "train_vs_heldout_kubri_2d": _summarize_bucket(train_vs_heldout_kubri),
            "train_vs_dev_all": _summarize_bucket(train_vs_dev),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--kubri-train-dir", type=Path, required=True)
    parser.add_argument("--kubri-dev-val-dir", type=Path, required=True)
    parser.add_argument("--kubricount-transfer-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--dhash-threshold", type=int, default=5)
    parser.add_argument("--cosine-threshold", type=float, default=0.99)
    args = parser.parse_args()

    result = audit_dataset(
        benchmark_dir=args.benchmark_dir,
        kubri_train_dir=args.kubri_train_dir,
        kubri_dev_val_dir=args.kubri_dev_val_dir,
        kubricount_transfer_dir=args.kubricount_transfer_dir,
        dhash_threshold=args.dhash_threshold,
        cosine_threshold=args.cosine_threshold,
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("%s", json.dumps(result["exact_and_metadata_checks"], indent=2))
    for name, bucket in result["perceptual_cross_split_audit"].items():
        logger.info(
            "%s: pairs=%d dhash_min=%d rgb16_max=%s center32_max=%s cos_hits=%d center_hits=%d joint_hits=%d",
            name,
            bucket["num_pairs"],
            bucket["dhash_min_hamming"],
            bucket["rgb16_cosine_max"],
            bucket["center32_cosine_max"],
            bucket["cosine_near_dup_count"],
            bucket["center32_near_dup_count"],
            bucket["joint_near_dup_count"],
        )


if __name__ == "__main__":
    main()
