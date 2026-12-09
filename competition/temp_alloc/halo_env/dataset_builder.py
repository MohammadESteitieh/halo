"""Build text-only HuggingFace-compatible JSONL datasets from ``private_scene_manifest.jsonl``."""

import argparse
import json
import logging
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

FORBIDDEN_IMAGE_COLUMNS = frozenset({"image", "images", "pixel_values"})
TARGET_SPLITS = ("halo_train", "dev_val", "confirmatory")
EXPECTED_SPLIT_COUNTS = {
    "halo_train": 120,
    "dev_val": 30,
    "confirmatory": 100,
}


@dataclass(frozen=True)
class BuiltDatasetsSummary:
    """Summary metadata and output paths produced by :func:`build_halo_datasets`."""

    output_paths: dict[str, Path]
    split_counts: dict[str, int]
    fallback_count: float


def format_controller_prompt(scene_id: str, *, max_turns: int = 5, t_cap: float = 1.3) -> str:
    """Format the Turn 1 text prompt for a jar scene without leaking ground truth."""
    return (
        f"Assign {max_turns} sequential sampling temperatures (turns 1..{max_turns}, max T={t_cap:g}) "
        f"for a vision estimator counting jelly beans in jar scene {scene_id}. "
        'Output JSON {"temperature": <float>} for Turn 1.'
    )


def rewrite_image_path(
    raw_path: str,
    *,
    source_image_root: str | Path | None = None,
    target_image_root: str | Path | None = None,
) -> str:
    """Rewrite a manifest ``image_path`` to ``target_image_root`` while preserving relative subpaths."""
    raw = str(raw_path).strip()
    if not raw:
        raise ValueError("Manifest row has an empty image_path")

    src = str(source_image_root).rstrip("/") if source_image_root is not None else None
    tgt = str(target_image_root).rstrip("/") if target_image_root is not None else None

    if tgt is None:
        if src is not None and not raw.startswith("/"):
            return str(PurePosixPath(src) / raw)
        return raw

    if src is not None and (raw == src or raw.startswith(src + "/")):
        rel = raw[len(src) :].lstrip("/")
    elif not raw.startswith("/"):
        rel = raw.lstrip("/")
    else:
        rel = PurePosixPath(raw).name

    if not rel:
        raise ValueError(f"Could not determine relative image path from {raw!r} under source_image_root={src!r}")
    return f"{tgt}/{rel}"


def _extract_true_count(row: Mapping[str, Any]) -> int:
    value = row.get("true_count")
    if value is None:
        value = row.get("retained_count")
    if value is None or isinstance(value, bool):
        raise ValueError(f"Manifest row for scene_id={row.get('scene_id')!r} is missing true_count")
    count = int(value)
    if count < 1:
        raise ValueError(f"Manifest row for scene_id={row.get('scene_id')!r} has non-positive count {count}")
    return count


def compute_fallback_from_manifest(
    rows: Sequence[Mapping[str, Any]],
    *,
    fallback_count: float | None = None,
) -> float:
    """Resolve frozen ``fallback_count = 10 ** median(log10(dev_pilot_truths))``."""
    if fallback_count is not None:
        val = float(fallback_count)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"fallback_count must be finite and > 0, got {fallback_count!r}")
        return val

    dev_pilot_counts = [_extract_true_count(r) for r in rows if r.get("split") == "dev_pilot"]
    if dev_pilot_counts:
        return float(10.0 ** statistics.median(math.log10(float(c)) for c in dev_pilot_counts))

    row_fallbacks = {
        float(r["fallback_count"])
        for r in rows
        if r.get("split") in TARGET_SPLITS and r.get("fallback_count") is not None
    }
    if len(row_fallbacks) == 1:
        val = next(iter(row_fallbacks))
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid manifest fallback_count={val!r}")
        return val

    raise ValueError(
        "Cannot resolve frozen fallback_count: manifest contains no 'dev_pilot' rows and no consistent fallback_count"
    )


def load_manifest_rows(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Read non-empty JSONL lines from ``private_scene_manifest.jsonl``."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}, got {type(record).__name__}")
            rows.append(record)
    if not rows:
        raise ValueError(f"Manifest file {path} is empty")
    return rows


def verify_zero_split_overlap(
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    splits_to_check: Sequence[str] = TARGET_SPLITS,
) -> None:
    """Assert zero ``scene_id`` and zero ``image_sha256`` overlap across target splits and within each split."""
    seen_scenes: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}

    for split_name in splits_to_check:
        split_rows = rows_by_split.get(split_name, ())
        local_scenes: set[str] = set()
        for row in split_rows:
            scene_id = str(row.get("scene_id") or "").strip()
            if not scene_id:
                raise ValueError(f"Split {split_name!r} has a row with missing scene_id")
            if scene_id in local_scenes:
                raise ValueError(f"Duplicate scene_id {scene_id!r} within split {split_name!r}")
            local_scenes.add(scene_id)
            if scene_id in seen_scenes:
                raise ValueError(
                    f"Data leakage detected: scene_id {scene_id!r} appears in both "
                    f"{seen_scenes[scene_id]!r} and {split_name!r}"
                )
            seen_scenes[scene_id] = split_name

            sha = row.get("image_sha256")
            if sha is not None:
                sha_str = str(sha).strip()
                if sha_str:
                    prev_split = seen_hashes.get(sha_str)
                    if prev_split is not None and prev_split != split_name:
                        raise ValueError(
                            f"Data leakage detected: image_sha256 {sha_str!r} appears in both "
                            f"{prev_split!r} and {split_name!r}"
                        )
                    seen_hashes[sha_str] = split_name


def build_halo_datasets(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    t_cap: float = 1.3,
    max_turns: int = 5,
    source_image_root: str | Path | None = None,
    target_image_root: str | Path | None = None,
    fallback_count: float | None = None,
    strict_counts: bool = False,
) -> BuiltDatasetsSummary:
    """Build ``halo_train.jsonl``, ``dev_val.jsonl``, and ``confirmatory.jsonl`` from the scene manifest."""
    if not math.isfinite(t_cap) or t_cap <= 0.0:
        raise ValueError(f"t_cap must be finite and > 0, got {t_cap!r}")
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns!r}")

    all_rows = load_manifest_rows(manifest_path)
    resolved_fallback = compute_fallback_from_manifest(all_rows, fallback_count=fallback_count)

    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        split = row.get("split")
        if isinstance(split, str) and split:
            rows_by_split.setdefault(split, []).append(row)

    all_present_splits = tuple(rows_by_split.keys())
    verify_zero_split_overlap(rows_by_split, splits_to_check=all_present_splits)

    missing_splits = [split for split in TARGET_SPLITS if not rows_by_split.get(split)]
    if missing_splits:
        raise ValueError(f"Manifest {manifest_path} is missing required split(s): {missing_splits}")

    if strict_counts:
        mismatched = {
            split: (len(rows_by_split[split]), expected)
            for split, expected in EXPECTED_SPLIT_COUNTS.items()
            if len(rows_by_split[split]) != expected
        }
        if mismatched:
            raise ValueError(f"Unexpected split counts (got, expected): {mismatched}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, Path] = {}
    built_counts: dict[str, int] = {}

    for split_name in TARGET_SPLITS:
        out_path = out_dir / f"{split_name}.jsonl"
        split_records: list[dict[str, Any]] = []
        for raw_row in rows_by_split[split_name]:
            scene_id = str(raw_row["scene_id"]).strip()
            true_count = _extract_true_count(raw_row)
            image_path = rewrite_image_path(
                str(raw_row["image_path"]),
                source_image_root=source_image_root,
                target_image_root=target_image_root,
            )
            record = {
                "prompt": format_controller_prompt(scene_id, max_turns=max_turns, t_cap=t_cap),
                "answer": str(true_count),
                "scene_id": scene_id,
                "image_path": image_path,
                "fallback_count": resolved_fallback,
            }
            bad_cols = sorted(FORBIDDEN_IMAGE_COLUMNS & set(record))
            if bad_cols:
                raise AssertionError(f"Output record contains forbidden image columns {bad_cols}")
            split_records.append(record)

        with out_path.open("w", encoding="utf-8") as handle:
            for record in split_records:
                handle.write(json.dumps(record) + "\n")

        output_paths[split_name] = out_path
        built_counts[split_name] = len(split_records)
        logger.info("Wrote %d rows to %s", len(split_records), out_path)

    return BuiltDatasetsSummary(
        output_paths=output_paths,
        split_counts=built_counts,
        fallback_count=resolved_fallback,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for building Halo Async-GRPO temperature-allocation JSONL splits."""
    parser = argparse.ArgumentParser(description="Build text-only Halo JSONL splits from private_scene_manifest.jsonl")
    parser.add_argument("--manifest", required=True, help="Path to private_scene_manifest.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory to write halo_train/dev_val/confirmatory.jsonl")
    parser.add_argument("--t-cap", type=float, default=1.3, help="Upper temperature cap stated in prompts")
    parser.add_argument("--max-turns", type=int, default=5, help="Sequential turns stated in prompts")
    parser.add_argument("--source-image-root", default=None, help="Prefix to strip from manifest image_path values")
    parser.add_argument("--target-image-root", default=None, help="Prefix to prepend to rewritten image_path values")
    parser.add_argument("--fallback-count", type=float, default=None, help="Override frozen dev_pilot median fallback")
    parser.add_argument(
        "--strict-counts",
        action="store_true",
        help="Require exact spec split sizes (120 halo_train, 30 dev_val, 100 confirmatory)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for building Halo text-only JSONL splits."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    summary = build_halo_datasets(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        t_cap=args.t_cap,
        max_turns=args.max_turns,
        source_image_root=args.source_image_root,
        target_image_root=args.target_image_root,
        fallback_count=args.fallback_count,
        strict_counts=args.strict_counts,
    )
    logger.info(
        "Dataset build complete (fallback_count=%.4f): %s",
        summary.fallback_count,
        {k: str(v) for k, v in summary.output_paths.items()},
    )


if __name__ == "__main__":
    main()
