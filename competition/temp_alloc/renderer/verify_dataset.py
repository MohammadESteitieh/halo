"""Read-only integrity verifier and deterministic packager for jar and KubriCount datasets."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import logging
import sys
import tarfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .splits import SPLIT_SIZES

logger = logging.getLogger(__name__)

EXPECTED_IMAGE_SIZE: tuple[int, int] = (768, 768)
EXPECTED_IMAGE_MODE = "RGB"
KUBRICOUNT_EXPECTED_SPLIT = "kubricount_transfer"
KUBRICOUNT_EXPECTED_COUNT = 50

FORBIDDEN_PUBLIC_ORACLE_FIELDS: frozenset[str] = frozenset(
    {
        "true_count",
        "visible_count",
        "visible_fraction",
        "fill_ratio",
        "opacity",
        "bean_scale",
        "seed",
        "jar_spec",
        "spawned_count",
        "removed_count",
        "target_count",
        "retained_count",
        "occlusion_regime",
        "target_occlusion",
        "count_stratum",
        "jar_shape",
        "style_group",
        "total_actual",
    }
)

# Only benign PNG encoding metadata keys are permitted in img.info; any text/EXIF/XMP or unknown key is rejected.
ALLOWED_PNG_INFO_KEYS: frozenset[str] = frozenset(
    {
        "dpi",
        "gamma",
        "icc_profile",
        "srgb",
        "chromaticity",
        "aspect",
        "interlace",
    }
)

_PUBLIC_ALIGNMENT_KEYS: tuple[str, ...] = (
    "scene_id",
    "split",
    "image_path",
    "image_sha256",
    "width",
    "height",
)


@dataclass(frozen=True)
class VerifiedImageEntry:
    """Verified on-disk image file mapped to its deterministic archive path."""

    scene_id: str
    split: str
    source_path: Path
    archive_rel_path: str
    image_sha256: str


@dataclass
class DatasetCheckResult:
    """Verification report for one dataset directory (benchmark or KubriCount)."""

    name: str
    root_dir: str
    passed: bool
    num_private_rows: int = 0
    num_public_rows: int = 0
    split_counts: dict[str, int] = field(default_factory=dict)
    expected_split_counts: dict[str, int] = field(default_factory=dict)
    verified_images: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class VerificationReport:
    """Combined verification and optional packaging report."""

    passed: bool
    allow_partial: bool
    benchmark_dir: str
    kubricount_dir: str | None
    benchmark: DatasetCheckResult
    kubricount: DatasetCheckResult | None = None
    cross_dataset_errors: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    package_tar: dict[str, Any] | None = None


def _is_path_inside(candidate: Path, parent: Path) -> bool:
    """Return True if ``candidate`` resolves to ``parent`` or any path inside ``parent``."""
    try:
        candidate.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_external_output_path(output_path: Path, protected_dirs: Sequence[Path], flag_name: str) -> None:
    """Refuse writing any output file inside a read-only source dataset directory."""
    for src_dir in protected_dirs:
        if _is_path_inside(output_path, src_dir):
            raise ValueError(
                f"{flag_name} ({output_path}) must be strictly outside source directory {src_dir}"
            )


def _read_jsonl_readonly(jsonl_path: Path, label: str, errors: list[str]) -> list[dict[str, Any]]:
    """Read a JSONL file strictly read-only, recording parse errors instead of raising."""
    if not jsonl_path.is_file():
        errors.append(f"{label}: missing file {jsonl_path}")
        return []
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{label}: invalid JSON at line {line_no}: {exc}")
                continue
            if not isinstance(parsed, dict):
                errors.append(f"{label}: line {line_no} is not a JSON object")
                continue
            rows.append(parsed)
    return rows


def _resolve_image_path(dataset_dir: Path, raw_image_path: str) -> tuple[Path | None, str]:
    """Resolve an image path read-only and compute its portable relative path under the dataset."""
    raw = raw_image_path.strip()
    if not raw:
        return None, ""
    img_path = Path(raw)
    if img_path.is_absolute():
        if img_path.is_file():
            return img_path, f"images/{img_path.name}"
        fallback = dataset_dir / "images" / img_path.name
        if fallback.is_file():
            return fallback, f"images/{img_path.name}"
        return img_path, f"images/{img_path.name}"

    rel_posix = img_path.as_posix().lstrip("/")
    resolved = dataset_dir / img_path
    return resolved, rel_posix


def _verify_png_file(
    png_path: Path,
    *,
    expected_sha256: str,
    scene_id: str,
    label: str,
    errors: list[str],
) -> bool:
    """Verify a PNG file's SHA-256, 768x768 RGB geometry, and absence of text/EXIF metadata."""
    if not png_path.is_file():
        errors.append(f"{label}[{scene_id}]: missing image file {png_path}")
        return False

    raw_bytes = png_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha256:
        errors.append(
            f"{label}[{scene_id}]: SHA-256 mismatch for {png_path.name} "
            f"(expected {expected_sha256}, got {actual_sha})"
        )
        return False

    try:
        with Image.open(png_path) as img:
            if img.format != "PNG":
                errors.append(f"{label}[{scene_id}]: expected PNG format, got {img.format!r}")
                return False
            if img.size != EXPECTED_IMAGE_SIZE:
                errors.append(
                    f"{label}[{scene_id}]: expected size {EXPECTED_IMAGE_SIZE}, got {img.size}"
                )
                return False
            if img.mode != EXPECTED_IMAGE_MODE:
                errors.append(
                    f"{label}[{scene_id}]: expected mode {EXPECTED_IMAGE_MODE!r}, got {img.mode!r}"
                )
                return False

            text_chunks = getattr(img, "text", None)
            if text_chunks:
                errors.append(
                    f"{label}[{scene_id}]: leaked PNG text metadata keys {sorted(text_chunks.keys())}"
                )
                return False

            disallowed_info_keys = sorted(
                str(key) for key in img.info if str(key).lower() not in ALLOWED_PNG_INFO_KEYS
            )
            if disallowed_info_keys:
                errors.append(
                    f"{label}[{scene_id}]: leaked PNG info metadata keys {disallowed_info_keys}"
                )
                return False

            exif = img.getexif()
            if exif:
                errors.append(
                    f"{label}[{scene_id}]: leaked EXIF metadata tags {sorted(exif.keys())}"
                )
                return False

            # Decode pixel payload to catch truncated/corrupted PNG streams.
            img.load()
    except OSError as exc:
        errors.append(f"{label}[{scene_id}]: unreadable PNG {png_path}: {exc}")
        return False

    return True


def _verify_single_dataset(
    dataset_dir: Path,
    *,
    name: str,
    expected_split_counts: Mapping[str, int],
    allow_partial: bool,
    global_seen_scene_ids: dict[str, str],
    global_seen_sha256: dict[str, str],
) -> tuple[DatasetCheckResult, list[VerifiedImageEntry]]:
    """Run all read-only integrity checks on one dataset directory."""
    errors: list[str] = []
    if not dataset_dir.is_dir():
        errors.append(f"{name}: directory does not exist: {dataset_dir}")
        return (
            DatasetCheckResult(
                name=name,
                root_dir=str(dataset_dir),
                passed=False,
                expected_split_counts=dict(expected_split_counts),
                errors=errors,
            ),
            [],
        )

    private_path = dataset_dir / "private_scene_manifest.jsonl"
    public_path = dataset_dir / "public_inference_index.jsonl"
    private_rows = _read_jsonl_readonly(private_path, f"{name}:private", errors)
    public_rows = _read_jsonl_readonly(public_path, f"{name}:public", errors)

    if len(private_rows) != len(public_rows):
        errors.append(
            f"{name}: row count mismatch between private_scene_manifest.jsonl ({len(private_rows)}) "
            f"and public_inference_index.jsonl ({len(public_rows)})"
        )

    if not private_rows:
        errors.append(f"{name}: private_scene_manifest.jsonl contains 0 records")

    # Check public index rows for oracle leaks and build scene_id lookup.
    public_by_scene: dict[str, dict[str, Any]] = {}
    for idx, pub_row in enumerate(public_rows):
        pub_scene_id = str(pub_row.get("scene_id") or "").strip()
        leaked_fields = sorted(FORBIDDEN_PUBLIC_ORACLE_FIELDS & set(pub_row.keys()))
        if leaked_fields:
            errors.append(
                f"{name}:public[{pub_scene_id or idx}]: forbidden oracle field(s) present: {leaked_fields}"
            )
        if not pub_scene_id:
            errors.append(f"{name}:public[row {idx}]: missing scene_id")
            continue
        if pub_scene_id in public_by_scene:
            errors.append(f"{name}:public: duplicate scene_id {pub_scene_id!r}")
            continue
        public_by_scene[pub_scene_id] = pub_row

    split_counter: Counter[str] = Counter()
    verified_entries: list[VerifiedImageEntry] = []

    for idx, priv_row in enumerate(private_rows):
        scene_id = str(priv_row.get("scene_id") or "").strip()
        split = str(priv_row.get("split") or "").strip()
        if not scene_id:
            errors.append(f"{name}:private[row {idx}]: missing scene_id")
            continue
        if not split:
            errors.append(f"{name}[{scene_id}]: missing split")
            continue

        split_counter[split] += 1

        if split not in expected_split_counts:
            errors.append(
                f"{name}[{scene_id}]: unexpected split {split!r}; expected one of {sorted(expected_split_counts)}"
            )

        # Duplicate scene_id check within and across datasets/splits.
        prev_scene_loc = global_seen_scene_ids.get(scene_id)
        if prev_scene_loc is not None:
            errors.append(
                f"{name}[{scene_id}]: duplicate scene_id already seen in {prev_scene_loc}"
            )
        else:
            global_seen_scene_ids[scene_id] = f"{name}:{split}"

        # Validate true_count >= 1.
        raw_true_count = priv_row.get("true_count")
        if (
            raw_true_count is None
            or isinstance(raw_true_count, bool)
            or not isinstance(raw_true_count, int)
            or raw_true_count < 1
        ):
            errors.append(f"{name}[{scene_id}]: invalid true_count={raw_true_count!r}; must be int >= 1")

        # Validate manifest declared dimensions.
        width = priv_row.get("width")
        height = priv_row.get("height")
        if width != EXPECTED_IMAGE_SIZE[0] or height != EXPECTED_IMAGE_SIZE[1]:
            errors.append(
                f"{name}[{scene_id}]: manifest dimensions ({width}, {height}) != {EXPECTED_IMAGE_SIZE}"
            )

        # Validate alignment with public_inference_index.jsonl.
        pub_row = public_by_scene.get(scene_id)
        if pub_row is None:
            errors.append(f"{name}[{scene_id}]: missing matching row in public_inference_index.jsonl")
        else:
            for key in _PUBLIC_ALIGNMENT_KEYS:
                if priv_row.get(key) != pub_row.get(key):
                    errors.append(
                        f"{name}[{scene_id}]: private/public mismatch on {key!r}: "
                        f"{priv_row.get(key)!r} != {pub_row.get(key)!r}"
                    )

        # Duplicate image_sha256 check across all splits and datasets.
        expected_sha = str(priv_row.get("image_sha256") or "").strip().lower()
        if len(expected_sha) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha):
            errors.append(f"{name}[{scene_id}]: invalid image_sha256={priv_row.get('image_sha256')!r}")
            continue

        prev_sha_loc = global_seen_sha256.get(expected_sha)
        if prev_sha_loc is not None:
            errors.append(
                f"{name}[{scene_id}]: duplicate image_sha256 {expected_sha} already seen in {prev_sha_loc}"
            )
        else:
            global_seen_sha256[expected_sha] = f"{name}:{split}:{scene_id}"

        raw_img_path = str(priv_row.get("image_path") or "")
        resolved_img, archive_rel = _resolve_image_path(dataset_dir, raw_img_path)
        if resolved_img is None:
            errors.append(f"{name}[{scene_id}]: empty image_path")
            continue

        if _verify_png_file(
            resolved_img,
            expected_sha256=expected_sha,
            scene_id=scene_id,
            label=name,
            errors=errors,
        ):
            verified_entries.append(
                VerifiedImageEntry(
                    scene_id=scene_id,
                    split=split,
                    source_path=resolved_img,
                    archive_rel_path=archive_rel,
                    image_sha256=expected_sha,
                )
            )

    # Check for public rows missing from private manifest.
    private_scene_ids = {str(r.get("scene_id") or "").strip() for r in private_rows}
    extra_public_ids = sorted(set(public_by_scene.keys()) - private_scene_ids)
    if extra_public_ids:
        errors.append(
            f"{name}: public_inference_index.jsonl has {len(extra_public_ids)} scene(s) absent from private manifest: "
            f"{extra_public_ids[:5]}"
        )

    # Split count verification.
    split_counts = dict(sorted(split_counter.items()))
    if not allow_partial:
        for exp_split, exp_count in expected_split_counts.items():
            got = split_counter.get(exp_split, 0)
            if got != exp_count:
                errors.append(
                    f"{name}: split {exp_split!r} count mismatch: expected {exp_count}, got {got}"
                )
    else:
        for split_name, got in split_counts.items():
            exp_cap = expected_split_counts.get(split_name)
            if exp_cap is not None and got > exp_cap:
                errors.append(
                    f"{name}: split {split_name!r} count {got} exceeds spec maximum {exp_cap}"
                )

    result = DatasetCheckResult(
        name=name,
        root_dir=str(dataset_dir),
        passed=not errors,
        num_private_rows=len(private_rows),
        num_public_rows=len(public_rows),
        split_counts=split_counts,
        expected_split_counts=dict(expected_split_counts),
        verified_images=len(verified_entries),
        errors=errors,
    )
    return result, verified_entries


def _add_deterministic_file(tar: tarfile.TarFile, src_path: Path, arcname: str) -> None:
    """Add a file to a tar archive with normalized deterministic metadata."""
    data = src_path.read_bytes()
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tar.addfile(info, io.BytesIO(data))


def _package_verified_tar(
    tar_path: Path,
    *,
    benchmark_dir: Path,
    benchmark_entries: Sequence[VerifiedImageEntry],
    kubricount_dir: Path | None,
    kubricount_entries: Sequence[VerifiedImageEntry],
) -> dict[str, Any]:
    """Write a deterministic ``.tar.gz`` archive of only verified manifests and PNGs."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    members: list[tuple[str, Path]] = [
        ("benchmark/private_scene_manifest.jsonl", benchmark_dir / "private_scene_manifest.jsonl"),
        ("benchmark/public_inference_index.jsonl", benchmark_dir / "public_inference_index.jsonl"),
    ]
    for entry in benchmark_entries:
        members.append((f"benchmark/{entry.archive_rel_path}", entry.source_path))

    if kubricount_dir is not None:
        members.extend(
            [
                (
                    "kubricount_transfer/private_scene_manifest.jsonl",
                    kubricount_dir / "private_scene_manifest.jsonl",
                ),
                (
                    "kubricount_transfer/public_inference_index.jsonl",
                    kubricount_dir / "public_inference_index.jsonl",
                ),
            ]
        )
        for entry in kubricount_entries:
            members.append((f"kubricount_transfer/{entry.archive_rel_path}", entry.source_path))

    # Deduplicate by arcname and sort lexicographically for byte-identical determinism.
    unique_members = sorted(dict(members).items(), key=lambda item: item[0])

    tmp_tar = tar_path.parent / f".{tar_path.name}.tmp"
    try:
        with (
            tmp_tar.open("wb") as raw_fh,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh,
            tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as tar,
        ):
            for arcname, src_path in unique_members:
                _add_deterministic_file(tar, src_path, arcname)
        tmp_tar.replace(tar_path)
    except Exception:
        if tmp_tar.exists():
            tmp_tar.unlink()
        raise

    tar_bytes = tar_path.read_bytes()
    return {
        "path": str(tar_path),
        "num_files": len(unique_members),
        "size_bytes": len(tar_bytes),
        "sha256": hashlib.sha256(tar_bytes).hexdigest(),
    }


def verify_datasets(
    benchmark_dir: Path,
    *,
    kubricount_dir: Path | None = None,
    allow_partial: bool = False,
    package_tar: Path | None = None,
    json_out: Path | None = None,
) -> VerificationReport:
    """Verify benchmark (and optional KubriCount) dataset integrity strictly read-only."""
    protected_dirs = [benchmark_dir]
    if kubricount_dir is not None:
        protected_dirs.append(kubricount_dir)

    if package_tar is not None:
        _validate_external_output_path(package_tar, protected_dirs, "--package-tar")
    if json_out is not None:
        _validate_external_output_path(json_out, protected_dirs, "--json-out")

    global_seen_scene_ids: dict[str, str] = {}
    global_seen_sha256: dict[str, str] = {}

    bench_result, bench_entries = _verify_single_dataset(
        benchmark_dir,
        name="benchmark",
        expected_split_counts=SPLIT_SIZES,
        allow_partial=allow_partial,
        global_seen_scene_ids=global_seen_scene_ids,
        global_seen_sha256=global_seen_sha256,
    )

    kubri_result: DatasetCheckResult | None = None
    kubri_entries: list[VerifiedImageEntry] = []
    if kubricount_dir is not None:
        kubri_result, kubri_entries = _verify_single_dataset(
            kubricount_dir,
            name="kubricount_transfer",
            expected_split_counts={KUBRICOUNT_EXPECTED_SPLIT: KUBRICOUNT_EXPECTED_COUNT},
            allow_partial=allow_partial,
            global_seen_scene_ids=global_seen_scene_ids,
            global_seen_sha256=global_seen_sha256,
        )

    all_errors = list(bench_result.errors)
    if kubri_result is not None:
        all_errors.extend(kubri_result.errors)

    passed = not all_errors
    tar_info: dict[str, Any] | None = None
    if passed and package_tar is not None:
        tar_info = _package_verified_tar(
            package_tar,
            benchmark_dir=benchmark_dir,
            benchmark_entries=bench_entries,
            kubricount_dir=kubricount_dir,
            kubricount_entries=kubri_entries,
        )

    report = VerificationReport(
        passed=passed,
        allow_partial=allow_partial,
        benchmark_dir=str(benchmark_dir),
        kubricount_dir=str(kubricount_dir) if kubricount_dir is not None else None,
        benchmark=bench_result,
        kubricount=kubri_result,
        cross_dataset_errors=[],
        errors=all_errors,
        package_tar=tar_info,
    )

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for read-only dataset verification and packaging."""
    parser = argparse.ArgumentParser(
        description="Read-only verifier and deterministic packager for benchmark and KubriCount datasets."
    )
    parser.add_argument("--benchmark-dir", type=Path, required=True, help="Path to rendered benchmark directory.")
    parser.add_argument(
        "--kubricount-dir",
        type=Path,
        default=None,
        help="Optional path to KubriCount transfer directory.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Permit incomplete split counts (e.g. while rendering is in progress).",
    )
    parser.add_argument(
        "--package-tar",
        type=Path,
        default=None,
        help="Optional path outside source directories to write deterministic .tar.gz archive.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path outside source directories to write JSON verification report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on pass and 1 on any integrity failure."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    report = verify_datasets(
        benchmark_dir=args.benchmark_dir,
        kubricount_dir=args.kubricount_dir,
        allow_partial=args.allow_partial,
        package_tar=args.package_tar,
        json_out=args.json_out,
    )

    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Dataset verification: {status} (allow_partial={report.allow_partial})",
        f"  benchmark: {report.benchmark.verified_images}/{report.benchmark.num_private_rows} verified "
        f"splits={report.benchmark.split_counts}",
    ]
    if report.kubricount is not None:
        lines.append(
            f"  kubricount_transfer: {report.kubricount.verified_images}/{report.kubricount.num_private_rows} "
            f"verified splits={report.kubricount.split_counts}"
        )
    if report.package_tar is not None:
        lines.append(
            f"  packaged tar: {report.package_tar['path']} "
            f"({report.package_tar['num_files']} files, sha256={report.package_tar['sha256'][:16]}...)"
        )
    if report.errors:
        lines.append(f"  errors ({len(report.errors)}):")
        for err in report.errors[:25]:
            lines.append(f"    - {err}")
        if len(report.errors) > 25:
            lines.append(f"    - ... and {len(report.errors) - 25} more error(s)")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
