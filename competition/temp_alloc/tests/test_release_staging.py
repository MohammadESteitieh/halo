"""Tests for static HF Space builder, local release stager, and trajectory secret scanner."""

from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path

import pytest

from competition.temp_alloc.analysis.build_hf_space import FIGURE_SPECS, build_space
from competition.temp_alloc.analysis.prepare_trajectories import (
    prepare_trajectories,
    scan_and_optionally_redact_text,
)
from competition.temp_alloc.compute.stage_hf_release import stage_release

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_build_hf_space_generates_complete_static_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "space"
    summary = build_space(
        repo_root=REPO_ROOT,
        output_dir=out_dir,
        repo_url="https://github.com/example/halo",
        model_url="https://huggingface.co/example/model",
        dataset_url="https://huggingface.co/datasets/example/data",
    )

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    index_html = (out_dir / "index.html").read_text(encoding="utf-8")

    assert "sdk: static" in readme
    assert summary["figures_copied"] == len(FIGURE_SPECS)
    assert "Team lead: @MohammadESteitieh" in index_html
    assert "Platforms used" in index_html
    assert "0.037355" in index_html
    assert "0.027326" in index_html
    assert "0.032739" in index_html
    assert "0.046226" in index_html
    assert "70.96%" in index_html
    assert "91.89%" in index_html
    assert "cdbee75f17c01a7cc42f958dc650907174af0554" in index_html

    # Every referenced local image in index.html must exist on disk
    img_refs = re.findall(r'src="(assets/[^"]+)"', index_html)
    assert len(img_refs) == len(FIGURE_SPECS)
    for rel_img in img_refs:
        assert (out_dir / rel_img).is_file()


def test_stage_hf_release_refuses_in_repo_output_and_bad_hash(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt80"
    ckpt_dir.mkdir()
    (ckpt_dir / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"fake-weights")
    (ckpt_dir / "scheduler.pt").write_bytes(b"should-not-copy")

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "phase5_datasets.tar.gz").write_bytes(b"fake-tar")

    # Must refuse writing inside repo tree
    with pytest.raises(ValueError, match="outside the repository"):
        stage_release(
            repo_root=REPO_ROOT,
            output_dir=REPO_ROOT / "competition" / "_forbidden_stage",
            ckpt80_dir=ckpt_dir,
            step432_dir=None,
            datasets_dir=ds_dir,
            verify_expected_hashes=False,
        )

    # Must fail loud on SHA-256 mismatch when verification is on
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage_release(
            repo_root=REPO_ROOT,
            output_dir=tmp_path / "out_bad_hash",
            ckpt80_dir=ckpt_dir,
            step432_dir=None,
            datasets_dir=ds_dir,
            verify_expected_hashes=True,
        )

    # Succeeds cleanly when hashes match (or skip flag used in unit test) and excludes scheduler.pt
    out_ok = tmp_path / "out_ok"
    manifest = stage_release(
        repo_root=REPO_ROOT,
        output_dir=out_ok,
        ckpt80_dir=ckpt_dir,
        step432_dir=None,
        datasets_dir=ds_dir,
        hf_namespace="team-halo",
        verify_expected_hashes=False,
    )
    assert manifest["uploaded"] is False
    assert (out_ok / "model" / "adapter_model.safetensors").is_file()
    assert not (out_ok / "model" / "scheduler.pt").exists()
    assert "base_model: Qwen/Qwen3-4B-Instruct-2507" in (out_ok / "model" / "README.md").read_text(encoding="utf-8")
    assert "white-circle-halo-competition" in (out_ok / "dataset" / "README.md").read_text(encoding="utf-8")
    assert (out_ok / "space" / "index.html").is_file()
    assert (out_ok / "PUBLISH_COMMANDS.txt").is_file()


def test_prepare_trajectories_detects_and_redacts_secrets(tmp_path: Path) -> None:
    fake_hf = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    fake_gh = "ghp_" + "9876543210abcdefghijKLMNOPQR12"
    sample = json.dumps({"msg": f"normal line with {fake_hf} and {fake_gh}"}) + "\n"

    _, hits = scan_and_optionally_redact_text(sample, redact=False)
    rules = {h["rule"] for h in hits}
    assert {"hf_token", "github_pat"}.issubset(rules)

    redacted, hits_after = scan_and_optionally_redact_text(sample, redact=True)
    assert len(hits_after) == len(hits)
    assert fake_hf not in redacted
    assert fake_gh not in redacted
    assert "[REDACTED_HF_TOKEN]" in redacted
    assert "[REDACTED_GITHUB_PAT]" in redacted

    src = tmp_path / "session.jsonl"
    src.write_text(sample, encoding="utf-8")
    out_dir = tmp_path / "pkg"
    report = prepare_trajectories(inputs=[src], output_dir=out_dir, redact=True)

    assert report["regex_total_hits"] >= 2
    assert report["redaction_applied"] is True
    assert report["fits_under_10mb_repo_limit"] is True
    assert Path(report["archive_path"]).is_file()
    with tarfile.open(report["archive_path"], "r:gz") as tar:
        names = tar.getnames()
        assert "trajectories/session.jsonl" in names
        extracted = tar.extractfile("trajectories/session.jsonl").read().decode("utf-8")
        assert fake_hf not in extracted
        assert fake_gh not in extracted
