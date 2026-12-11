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
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/=]{24,}")),
    ("jwt_token", re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    ("slack_token", re.compile(r"xox[baprs]-[0-9A-Za-z\-]{10,}")),
    ("service_account_secret", re.compile(r'"(?:private_key_id|client_secret|refresh_token)"\s*:\s*"[^"]{12,}"')),
)


def scan_and_optionally_redact_text(text: str, *, redact: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """Return possibly redacted text and structured hit summaries without echoing full secrets."""
    hits: list[dict[str, Any]] = []
    out_lines: list[str] = []
    for line_no, line in enumerate(text.splitlines(keepends=True), start=1):
        new_line = line
        for rule_name, pattern in SECRET_PATTERNS:
            matches = list(pattern.finditer(new_line))
            if not matches:
                continue
            for match in matches:
                matched = match.group(0)
                prefix = matched[:6] + "..." if len(matched) > 10 else "***"
                hits.append(
                    {
                        "line": line_no,
                        "rule": rule_name,
                        "length": len(matched),
                        "preview": prefix,
                    }
                )
            if redact:
                new_line = pattern.sub(f"[REDACTED_{rule_name.upper()}]", new_line)
        out_lines.append(new_line)
    return "".join(out_lines), hits


def prepare_trajectories(
    *,
    inputs: list[Path],
    output_dir: Path,
    redact: bool = False,
) -> dict[str, Any]:
    """Scan trajectory files, optionally redact hits, package tar.gz, and emit report."""
    output_dir = output_dir.resolve()
    staged_dir = output_dir / "trajectories"
    staged_dir.mkdir(parents=True, exist_ok=True)

    file_reports: list[dict[str, Any]] = []
    total_hits = 0
    total_raw_bytes = 0

    for src in inputs:
        src = src.resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Trajectory input file not found: {src}")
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
    parser.add_argument("--input", type=Path, action="append", required=True, help="Trajectory JSONL file(s) to include")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory outside the repo to write staged archive")
    parser.add_argument("--redact", action="store_true", help="Replace matched secret patterns with [REDACTED_*]")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    prepare_trajectories(inputs=args.input, output_dir=args.output_dir, redact=args.redact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
