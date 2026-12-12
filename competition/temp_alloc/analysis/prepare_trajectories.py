"""Scan, optionally redact, and package coding-agent trajectories for submission review."""

from __future__ import annotations

import argparse
import json
import logging
import re
import tarfile
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

REPO_COMMIT_LIMIT_BYTES = 10 * 1024 * 1024

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(r"(?:ghp_|github_pat_|gho_|ghu_|ghs_)[A-Za-z0-9_]{20,}")),
    ("gcp_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("gcp_oauth_token", re.compile(r"ya29\.[0-9A-Za-z\-_.]{20,}")),
    ("openai_or_anthropic_key", re.compile(r"sk-(?:proj-|ant-)?[A-Za-z0-9\-_]{20,}")),
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    (
        "private_key_block",
        re.compile(
            r"-----BEGIN (?P<key_type>(?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY)-----"
            r".*?(?:-----END (?P=key_type)-----|\Z)",
            re.DOTALL,
        ),
    ),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/=]{24,}")),
    ("jwt_token", re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    ("slack_token", re.compile(r"xox[baprs]-[0-9A-Za-z\-]{10,}")),
    ("service_account_secret", re.compile(r'"(?:private_key_id|client_secret|refresh_token)"\s*:\s*"[^"]{12,}"')),
)


def scan_and_optionally_redact_text(text: str, *, redact: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Return redacted text and hit summaries; an unterminated PEM block consumes the remaining text."""
    hits: list[dict[str, Any]] = []
    for rule_name, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            matched = match.group(0)
            hits.append(
                {
                    "line": text.count("\n", 0, match.start()) + 1,
                    "rule": rule_name,
                    "length": len(matched),
                    "preview": matched[:6] + "..." if len(matched) > 10 else "***",
                }
            )
    if redact:
        for rule_name, pattern in SECRET_PATTERNS:
            text = pattern.sub(f"[REDACTED_{rule_name.upper()}]", text)
    return text, sorted(hits, key=lambda hit: hit["line"])


def prepare_trajectories(
    *,
    inputs: list[Path],
    output_dir: Path,
    redact: bool = False,
) -> dict[str, Any]:
    """Package uniquely named inputs into a new directory; reject reused output before writing."""
    output_dir = output_dir.resolve()
    sources = [src.resolve() for src in inputs]
    if not sources:
        raise ValueError("At least one trajectory input is required")
    names: set[str] = set()
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Trajectory input file not found: {src}")
        if src.name.casefold() in names:
            raise ValueError(f"Duplicate trajectory filename {src.name!r}; use distinct input filenames")
        names.add(src.name.casefold())
    if output_dir.exists():
        raise FileExistsError(f"Trajectory output already exists: {output_dir}; choose a new output directory")
    output_dir.mkdir(parents=True)
    staged_dir = output_dir / "trajectories"
    staged_dir.mkdir()

    file_reports: list[dict[str, Any]] = []
    total_hits = 0
    total_raw_bytes = 0

    for src in sources:
        raw_text = src.read_text(encoding="utf-8", errors="replace")
        total_raw_bytes += len(raw_text.encode("utf-8"))
        processed_text, hits = scan_and_optionally_redact_text(raw_text, redact=redact)
        total_hits += len(hits)
        dst = staged_dir / src.name
        dst.write_text(processed_text, encoding="utf-8")
        file_reports.append(
            {
                "source": str(src),
                "staged_name": src.name,
                "raw_bytes": src.stat().st_size,
                "staged_bytes": dst.stat().st_size,
                "hit_count": len(hits),
                "hits_sample": hits[:25],
                "redacted": redact and bool(hits),
            }
        )

    archive_path = output_dir / "trajectories.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(staged_dir, arcname="trajectories")

    archive_bytes = archive_path.stat().st_size
    fits_in_repo = archive_bytes < REPO_COMMIT_LIMIT_BYTES
    trufflehog_cmd = f'trufflehog filesystem "{staged_dir}"'
    docker_trufflehog_cmd = (
        f'docker run --rm -v "{output_dir}:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories'
    )

    report = {
        "output_dir": str(output_dir),
        "staged_dir": str(staged_dir),
        "archive_path": str(archive_path),
        "archive_bytes": archive_bytes,
        "archive_mb": round(archive_bytes / (1024 * 1024), 3),
        "total_raw_bytes": total_raw_bytes,
        "fits_under_10mb_repo_limit": fits_in_repo,
        "recommended_host": "repo_commit_or_hf" if fits_in_repo else "huggingface_upload_required",
        "regex_total_hits": total_hits,
        "redaction_applied": redact,
        "files": file_reports,
        "trufflehog_verification_commands": [trufflehog_cmd, docker_trufflehog_cmd],
    }
    (output_dir / "trajectory_scan_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Packaged %d trajectory file(s) -> %s (%.3f MB, regex_hits=%d, fits_10mb=%s)",
        len(inputs),
        archive_path,
        report["archive_mb"],
        total_hits,
        fits_in_repo,
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, action="append", required=True, help="Trajectory JSONL file(s) to include"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory outside the repo for staged archive"
    )
    parser.add_argument("--redact", action="store_true", help="Replace matched secret patterns with [REDACTED_*]")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    prepare_trajectories(inputs=args.input, output_dir=args.output_dir, redact=args.redact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
