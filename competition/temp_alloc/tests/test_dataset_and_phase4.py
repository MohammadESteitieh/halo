"""Unit tests for read-only dataset verification/packaging and Phase 4 Halo orchestration."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, PngImagePlugin

from competition.temp_alloc.compute import run_phase4_halo
from competition.temp_alloc.renderer import verify_dataset
from competition.temp_alloc.renderer.splits import SPLIT_SIZES

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "competition" / "temp_alloc" / "configs" / "async_grpo_temp_controller.yaml"


def _save_clean_rgb_png(
    path: Path,
    *,
    color: tuple[int, int, int],
    size: tuple[int, int] = (768, 768),
    pnginfo: PngImagePlugin.PngInfo | None = None,
    dpi: tuple[int, int] | None = None,
) -> str:
    """Write a fast lossless 8-bit RGB PNG and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    save_kwargs: dict[str, Any] = {
        "format": "PNG",
        "pnginfo": pnginfo if pnginfo is not None else PngImagePlugin.PngInfo(),
        "compress_level": 1,
    }
    if dpi is not None:
        save_kwargs["dpi"] = dpi
    img.save(path, **save_kwargs)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_dataset(
    root: Path,
    split_counts: Mapping[str, int],
    *,
    id_prefix: str = "",
    color_offset: int = 0,
    absolute_image_paths: bool = False,
    include_public_prompt: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create synthetic verified private/public manifests and 768x768 RGB PNGs."""
    root.mkdir(parents=True, exist_ok=True)
    private_rows: list[dict[str, Any]] = []
    public_rows: list[dict[str, Any]] = []

    idx_global = color_offset
    for split_name, count in split_counts.items():
        for i in range(count):
            scene_id = f"{id_prefix}{split_name}_{i:03d}"
            filename = hashlib.sha256(scene_id.encode("utf-8")).hexdigest()[:16] + ".png"
            rel_path = f"images/{filename}"
            full_path = root / rel_path
            color = (
                idx_global & 0xFF,
                (idx_global >> 8) & 0xFF,
                (idx_global >> 16) & 0xFF,
            )
            idx_global += 1
            sha = _save_clean_rgb_png(full_path, color=color)
            manifest_img_path = str(full_path.resolve()) if absolute_image_paths else rel_path

            priv: dict[str, Any] = {
                "scene_id": scene_id,
                "split": split_name,
                "image_path": manifest_img_path,
                "image_sha256": sha,
                "width": 768,
                "height": 768,
                "true_count": 25 + (i % 200),
                "visible_count": 15 + (i % 100),
                "visible_fraction": 0.65,
                "fill_ratio": 0.52,
                "opacity": 0.85,
                "bean_scale": 1.0,
                "seed": 1000 + idx_global,
                "spawned_count": 25 + (i % 200),
                "removed_count": 0,
                "jar_spec": {"shape": "cylinder_mason"},
            }
            pub: dict[str, Any] = {
                "scene_id": scene_id,
                "split": split_name,
                "image_path": manifest_img_path,
                "image_sha256": sha,
                "width": 768,
                "height": 768,
            }
            if include_public_prompt:
                prompt_text = "Estimate the total number of visible objects. Return one positive integer."
                priv["prompt"] = prompt_text
                pub["prompt"] = prompt_text
            private_rows.append(priv)
            public_rows.append(pub)

    (root / "private_scene_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in private_rows) + "\n",
        encoding="utf-8",
    )
    (root / "public_inference_index.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in public_rows) + "\n",
        encoding="utf-8",
    )
    return private_rows, public_rows


def test_verify_dataset_valid_full_spec_and_deterministic_package_tar(tmp_path: Path) -> None:
    """Verify full 330-scene benchmark + 50-scene KubriCount and deterministic tar packaging."""
    bench_dir = tmp_path / "benchmark"
    kubri_dir = tmp_path / "kubricount_transfer"
    _build_synthetic_dataset(bench_dir, SPLIT_SIZES, color_offset=0)
    _build_synthetic_dataset(
        kubri_dir,
        {"kubricount_transfer": 50},
        id_prefix="kubri_",
        color_offset=500,
        absolute_image_paths=True,
        include_public_prompt=True,
    )
    # Place an unreferenced stray file inside benchmark/images to confirm packager excludes it.
    stray_file = bench_dir / "images" / "in_progress_unreferenced.png"
    _save_clean_rgb_png(stray_file, color=(1, 2, 3))

    bench_files_before = sorted(p.relative_to(bench_dir).as_posix() for p in bench_dir.rglob("*"))
    kubri_files_before = sorted(p.relative_to(kubri_dir).as_posix() for p in kubri_dir.rglob("*"))

    tar_path = tmp_path / "out" / "verified_datasets.tar.gz"
    tar_path_2 = tmp_path / "out" / "verified_datasets_2.tar.gz"
    json_out = tmp_path / "out" / "verify_report.json"

    rc = verify_dataset.main(
        [
            "--benchmark-dir",
            str(bench_dir),
            "--kubricount-dir",
            str(kubri_dir),
            "--package-tar",
            str(tar_path),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    assert tar_path.is_file()
    assert json_out.is_file()

    # Source directories remain strictly untouched.
    assert sorted(p.relative_to(bench_dir).as_posix() for p in bench_dir.rglob("*")) == bench_files_before
    assert sorted(p.relative_to(kubri_dir).as_posix() for p in kubri_dir.rglob("*")) == kubri_files_before

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["benchmark"]["verified_images"] == 330
    assert report["benchmark"]["split_counts"] == dict(sorted(SPLIT_SIZES.items()))
    assert report["kubricount"]["verified_images"] == 50
    assert report["kubricount"]["split_counts"] == {"kubricount_transfer": 50}
    assert report["package_tar"]["num_files"] == (330 + 2) + (50 + 2)

    # Extract tar and confirm exact contents (and absence of stray file).
    extract_dir = tmp_path / "extracted"
    with tarfile.open(tar_path, "r:gz") as tar:
        names = tar.getnames()
        tar.extractall(extract_dir, filter="data")

    assert "benchmark/private_scene_manifest.jsonl" in names
    assert "benchmark/public_inference_index.jsonl" in names
    assert "kubricount_transfer/private_scene_manifest.jsonl" in names
    assert "kubricount_transfer/public_inference_index.jsonl" in names
    assert "benchmark/images/in_progress_unreferenced.png" not in names
    assert len([n for n in names if n.startswith("benchmark/images/")]) == 330
    assert len([n for n in names if n.startswith("kubricount_transfer/images/")]) == 50

    # Determinism check: packaging again yields byte-identical archive.
    rc2 = verify_dataset.main(
        [
            "--benchmark-dir",
            str(bench_dir),
            "--kubricount-dir",
            str(kubri_dir),
            "--package-tar",
            str(tar_path_2),
        ]
    )
    assert rc2 == 0
    assert tar_path.read_bytes() == tar_path_2.read_bytes()


def test_verify_dataset_rejects_sha256_mismatch(tmp_path: Path) -> None:
    """Corrupted PNG bytes failing SHA-256 verification cause a non-zero exit."""
    bench_dir = tmp_path / "bench_sha"
    priv_rows, _ = _build_synthetic_dataset(bench_dir, {"preflight": 2})
    img_path = bench_dir / priv_rows[0]["image_path"]
    _save_clean_rgb_png(img_path, color=(250, 250, 250))

    report = verify_dataset.verify_datasets(bench_dir, allow_partial=True)
    assert report.passed is False
    assert any("SHA-256 mismatch" in err for err in report.errors)
    assert verify_dataset.main(["--benchmark-dir", str(bench_dir), "--allow-partial"]) == 1


def test_verify_dataset_rejects_png_text_metadata_leak_and_allows_benign_dpi(tmp_path: Path) -> None:
    """PNG tEXt/info metadata leaks are rejected while benign encoding fields like dpi pass."""
    # Benign dpi metadata passes.
    benign_dir = tmp_path / "bench_benign"
    priv_rows, pub_rows = _build_synthetic_dataset(benign_dir, {"preflight": 1}, color_offset=10)
    benign_img = benign_dir / priv_rows[0]["image_path"]
    benign_sha = _save_clean_rgb_png(benign_img, color=(12, 34, 56), dpi=(72, 72))
    priv_rows[0]["image_sha256"] = benign_sha
    pub_rows[0]["image_sha256"] = benign_sha
    (benign_dir / "private_scene_manifest.jsonl").write_text(json.dumps(priv_rows[0]) + "\n", encoding="utf-8")
    (benign_dir / "public_inference_index.jsonl").write_text(json.dumps(pub_rows[0]) + "\n", encoding="utf-8")
    assert verify_dataset.verify_datasets(benign_dir, allow_partial=True).passed is True

    # Text metadata chunk leak fails even when SHA-256 matches the tainted PNG.
    leak_dir = tmp_path / "bench_leak"
    priv_l, pub_l = _build_synthetic_dataset(leak_dir, {"preflight": 1}, color_offset=20)
    leak_img = leak_dir / priv_l[0]["image_path"]
    bad_info = PngImagePlugin.PngInfo()
    bad_info.add_text("parameters", "true_count=99")
    bad_info.add_text("comment", "blender secret")
    tainted_sha = _save_clean_rgb_png(leak_img, color=(20, 40, 60), pnginfo=bad_info)
    priv_l[0]["image_sha256"] = tainted_sha
    pub_l[0]["image_sha256"] = tainted_sha
    (leak_dir / "private_scene_manifest.jsonl").write_text(json.dumps(priv_l[0]) + "\n", encoding="utf-8")
    (leak_dir / "public_inference_index.jsonl").write_text(json.dumps(pub_l[0]) + "\n", encoding="utf-8")

    report = verify_dataset.verify_datasets(leak_dir, allow_partial=True)
    assert report.passed is False
    assert any("leaked PNG" in err for err in report.errors)
    assert verify_dataset.main(["--benchmark-dir", str(leak_dir), "--allow-partial"]) == 1


def test_verify_dataset_rejects_public_oracle_field_leak(tmp_path: Path) -> None:
    """Any oracle field inside public_inference_index.jsonl is rejected."""
    bench_dir = tmp_path / "bench_oracle"
    _, pub_rows = _build_synthetic_dataset(bench_dir, {"preflight": 2}, color_offset=30)
    pub_rows[1]["true_count"] = 88
    pub_rows[1]["visible_fraction"] = 0.51
    (bench_dir / "public_inference_index.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pub_rows) + "\n",
        encoding="utf-8",
    )

    report = verify_dataset.verify_datasets(bench_dir, allow_partial=True)
    assert report.passed is False
    assert any("forbidden oracle field" in err for err in report.errors)


def test_verify_dataset_rejects_cross_split_duplicates_and_enforces_readonly_output(tmp_path: Path) -> None:
    """Duplicate scene_id or image_sha256 across splits fail, and writing into source dir is refused."""
    # Cross-split duplicate image_sha256.
    dup_sha_dir = tmp_path / "bench_dup_sha"
    priv_rows, pub_rows = _build_synthetic_dataset(dup_sha_dir, {"dev_pilot": 1, "confirmatory": 1}, color_offset=40)
    img0 = dup_sha_dir / priv_rows[0]["image_path"]
    img1 = dup_sha_dir / priv_rows[1]["image_path"]
    img1.write_bytes(img0.read_bytes())
    dup_sha = priv_rows[0]["image_sha256"]
    priv_rows[1]["image_sha256"] = dup_sha
    pub_rows[1]["image_sha256"] = dup_sha
    (dup_sha_dir / "private_scene_manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in priv_rows) + "\n", encoding="utf-8"
    )
    (dup_sha_dir / "public_inference_index.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pub_rows) + "\n", encoding="utf-8"
    )
    report_sha = verify_dataset.verify_datasets(dup_sha_dir, allow_partial=True)
    assert report_sha.passed is False
    assert any("duplicate image_sha256" in err for err in report_sha.errors)

    # Cross-split duplicate scene_id.
    dup_id_dir = tmp_path / "bench_dup_id"
    priv2, pub2 = _build_synthetic_dataset(dup_id_dir, {"dev_pilot": 1, "confirmatory": 1}, color_offset=50)
    priv2[1]["scene_id"] = priv2[0]["scene_id"]
    pub2[1]["scene_id"] = pub2[0]["scene_id"]
    (dup_id_dir / "private_scene_manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in priv2) + "\n", encoding="utf-8"
    )
    (dup_id_dir / "public_inference_index.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pub2) + "\n", encoding="utf-8"
    )
    report_id = verify_dataset.verify_datasets(dup_id_dir, allow_partial=True)
    assert report_id.passed is False
    assert any("duplicate scene_id" in err for err in report_id.errors)

    # Partial fails without --allow-partial; writing tar inside source dir raises ValueError.
    clean_partial = tmp_path / "bench_partial"
    _build_synthetic_dataset(clean_partial, {"preflight": 2}, color_offset=60)
    assert verify_dataset.verify_datasets(clean_partial, allow_partial=False).passed is False
    with pytest.raises(ValueError, match="strictly outside"):
        verify_dataset.verify_datasets(
            clean_partial,
            allow_partial=True,
            package_tar=clean_partial / "bad.tar.gz",
        )


def test_run_phase4_halo_has_no_eager_modal_import() -> None:
    """run_phase4_halo.py must never import modal eagerly."""
    src_path = Path(run_phase4_halo.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "modal" not in imported


def test_run_phase4_halo_dry_run_prints_runnable_multi_gpu_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run validates topology, prints exact multi-GPU launch commands, and writes nothing."""
    bench_dir = tmp_path / "bench"
    kubri_dir = tmp_path / "kubri"
    out_dir = tmp_path / "phase4_out"

    rc = run_phase4_halo.main(
        [
            "--benchmark-dir",
            str(bench_dir),
            "--kubricount-dir",
            str(kubri_dir),
            "--output-dir",
            str(out_dir),
            "--config",
            str(CONFIG_PATH),
            "--policy-vllm-url",
            "http://127.0.0.1:8000",
            "--vlm-base-url",
            "http://127.0.0.1:8001/v1",
            "--seeds",
            "0,1,2",
            "--cuda-policy-gpus",
            "0",
            "--cuda-vlm-gpu",
            "1",
            "--cuda-trainer-gpus",
            "2,3",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()

    stdout = capsys.readouterr().out
    assert "CUDA_VISIBLE_DEVICES=0" in stdout
    assert "CUDA_VISIBLE_DEVICES=1" in stdout
    assert "CUDA_VISIBLE_DEVICES=2,3" in stdout
    assert "--weight-transfer-config" in stdout
    assert "--mm-processor-kwargs" in stdout
    assert "589824" in stdout
    assert "dataset_builder" in stdout
    assert "--strict-counts" in stdout
    assert "torchrun --nproc_per_node=2" in stdout
    assert "train_controller.py" in stdout
    assert "eval_controller" in stdout
    assert "--split-name confirmatory" in stdout
    assert "--split-name ood_transfer" in stdout
    assert "--split-name kubricount_transfer" in stdout


def test_run_phase4_halo_rejects_colliding_ports_and_overlapping_gpus() -> None:
    """Topology validator rejects colliding ports on the same host and overlapping CUDA GPUs."""
    with pytest.raises(ValueError, match="Port collision"):
        run_phase4_halo.validate_topology(
            policy_vllm_url="http://127.0.0.1:8000",
            vlm_base_url="http://localhost:8000/v1",
        )

    with pytest.raises(ValueError, match="Overlapping CUDA_VISIBLE_DEVICES"):
        run_phase4_halo.validate_topology(
            policy_vllm_url="http://127.0.0.1:8000",
            vlm_base_url="http://127.0.0.1:8001/v1",
            cuda_policy_gpus="0",
            cuda_vlm_gpu="0",
            cuda_trainer_gpus="2,3",
        )

    with pytest.raises(ValueError, match="Overlapping CUDA_VISIBLE_DEVICES"):
        run_phase4_halo.validate_topology(
            policy_vllm_url="http://127.0.0.1:8000",
            vlm_base_url="http://127.0.0.1:8001/v1",
            cuda_policy_gpus="0",
            cuda_vlm_gpu="1",
            cuda_trainer_gpus="1,2",
        )

    with pytest.raises(ValueError, match="Duplicate GPU ID"):
        run_phase4_halo.validate_topology(
            policy_vllm_url="http://127.0.0.1:8000",
            vlm_base_url="http://127.0.0.1:8001/v1",
            cuda_trainer_gpus="2,2",
        )

    # Same port on distinct hosts with disjoint GPUs is valid.
    valid = run_phase4_halo.validate_topology(
        policy_vllm_url="http://node-a:8000",
        vlm_base_url="http://node-b:8000/v1",
        cuda_policy_gpus="0",
        cuda_vlm_gpu="1",
        cuda_trainer_gpus="2,3",
    )
    assert valid.policy_gpus == ("0",)
    assert valid.vlm_gpus == ("1",)
    assert valid.trainer_gpus == ("2", "3")

    # allow_colocated_vlm_policy=True permits policy+vlm sharing GPU 0 while keeping trainer disjoint.
    coloc = run_phase4_halo.validate_topology(
        policy_vllm_url="http://127.0.0.1:8000",
        vlm_base_url="http://127.0.0.1:8001/v1",
        cuda_policy_gpus="0",
        cuda_vlm_gpu="0",
        cuda_trainer_gpus="1",
        allow_colocated_vlm_policy=True,
    )
    assert coloc.policy_gpus == ("0",)
    assert coloc.vlm_gpus == ("0",)
    assert coloc.trainer_gpus == ("1",)

    # Even with allow_colocated_vlm_policy=True, policy-vs-trainer and vlm-vs-trainer overlaps remain forbidden.
    with pytest.raises(ValueError, match="Overlapping CUDA_VISIBLE_DEVICES"):
        run_phase4_halo.validate_topology(
            policy_vllm_url="http://127.0.0.1:8000",
            vlm_base_url="http://127.0.0.1:8001/v1",
            cuda_policy_gpus="1",
            cuda_vlm_gpu="0",
            cuda_trainer_gpus="1",
            allow_colocated_vlm_policy=True,
        )

    with pytest.raises(ValueError, match="Overlapping CUDA_VISIBLE_DEVICES"):
        run_phase4_halo.validate_topology(
            policy_vllm_url="http://127.0.0.1:8000",
            vlm_base_url="http://127.0.0.1:8001/v1",
            cuda_policy_gpus="0",
            cuda_vlm_gpu="1",
            cuda_trainer_gpus="1",
            allow_colocated_vlm_policy=True,
        )


def test_run_phase4_halo_eval_only_merges_bundle_and_writes_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--eval-only builds datasets, runs mocked 3-seed evals, merges Phase 3 bundle, and writes reports."""
    bench_dir = tmp_path / "benchmark"
    kubri_dir = tmp_path / "kubricount_transfer"
    _build_synthetic_dataset(
        bench_dir,
        {
            "dev_pilot": 2,
            "dev_val": 2,
            "halo_train": 3,
            "confirmatory": 3,
            "ood_transfer": 2,
        },
        color_offset=100,
    )
    _build_synthetic_dataset(
        kubri_dir,
        {"kubricount_transfer": 2},
        id_prefix="kubri_",
        color_offset=200,
        absolute_image_paths=True,
        include_public_prompt=True,
    )

    phase3_bundle_path = tmp_path / "phase3_results_bundle.json"
    phase3_payload = {
        "equivalence_margin": 0.005,
        "confirmatory_contrasts": [
            {
                "name": "5D vs 1D (Primary)",
                "n_scenes": 3,
                "mean_diff": -0.002,
                "ci_low": -0.004,
                "ci_high": -0.0005,
                "wilcoxon_p": 0.02,
                "holm_p": None,
                "verdict": "superior",
            }
        ],
    }
    phase3_original_text = json.dumps(phase3_payload, indent=2) + "\n"
    phase3_bundle_path.write_text(phase3_original_text, encoding="utf-8")

    base_summary_path = tmp_path / "base_confirmatory_summary.json"
    base_summary_path.write_text(
        json.dumps(
            {
                "split": "confirmatory",
                "seeds": [0, 1, 2],
                "overall": {"mse_log10": 0.024, "rmse_log10": 0.1549, "mae_beans": 19.5},
                "per_seed": {
                    "0": {"mse_log10": 0.025},
                    "1": {"mse_log10": 0.023},
                    "2": {"mse_log10": 0.024},
                },
            }
        ),
        encoding="utf-8",
    )

    invoked_cmds: list[list[str]] = []
    mock_mses = {
        "confirmatory": {"0": 0.015, "1": 0.014, "2": 0.016},
        "ood_transfer": {"0": 0.020, "1": 0.019, "2": 0.021},
        "kubricount_transfer": {"0": 0.030, "1": 0.028, "2": 0.031},
    }

    def fake_run_subprocess(cmd: Sequence[str], *, env_overrides: Mapping[str, str] | None = None) -> None:
        del env_overrides
        cmd_list = list(cmd)
        invoked_cmds.append(cmd_list)
        assert "train_controller.py" not in " ".join(cmd_list)
        out_idx = cmd_list.index("--output-dir") + 1
        split_idx = cmd_list.index("--split-name") + 1
        eval_out = Path(cmd_list[out_idx])
        split_name = cmd_list[split_idx]
        per_seed = {
            s: {"mse_log10": v, "rmse_log10": v**0.5, "mae_beans": 12.0}
            for s, v in mock_mses[split_name].items()
        }
        mean_mse = sum(mock_mses[split_name].values()) / 3.0
        summary = {
            "controller_model": "Qwen/Qwen3-4B-Instruct-2507",
            "vlm_model": "Qwen/Qwen3-VL-30B-A3B-Instruct",
            "split": split_name,
            "seeds": [0, 1, 2],
            "overall": {"mse_log10": mean_mse, "rmse_log10": mean_mse**0.5, "mae_beans": 12.0},
            "per_seed": per_seed,
            "static_baselines": {},
            "paired_contrasts": {},
        }
        eval_out.mkdir(parents=True, exist_ok=True)
        (eval_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    monkeypatch.setattr(run_phase4_halo, "run_subprocess", fake_run_subprocess)

    out_dir = tmp_path / "phase4_eval_out"
    rc = run_phase4_halo.main(
        [
            "--benchmark-dir",
            str(bench_dir),
            "--kubricount-dir",
            str(kubri_dir),
            "--phase3-bundle",
            str(phase3_bundle_path),
            "--base-eval-summary",
            str(base_summary_path),
            "--output-dir",
            str(out_dir),
            "--config",
            str(CONFIG_PATH),
            "--policy-vllm-url",
            "http://127.0.0.1:8000",
            "--vlm-base-url",
            "http://127.0.0.1:8001/v1",
            "--seeds",
            "0,1,2",
            "--eval-only",
            "--allow-partial",
        ]
    )
    assert rc == 0

    # Three eval_controller calls (confirmatory, ood_transfer, kubricount_transfer), zero training calls.
    assert len(invoked_cmds) == 3
    called_splits = [cmd[cmd.index("--split-name") + 1] for cmd in invoked_cmds]
    assert called_splits == ["confirmatory", "ood_transfer", "kubricount_transfer"]

    # Built Halo datasets exist and contain expected row counts.
    for split_name, exp_rows in (
        ("halo_train", 3),
        ("dev_val", 2),
        ("confirmatory", 3),
        ("ood_transfer", 2),
        ("kubricount_transfer", 2),
    ):
        ds_file = out_dir / "datasets" / f"{split_name}.jsonl"
        assert ds_file.is_file()
        lines = [line for line in ds_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == exp_rows

    # Original Phase 3 bundle was not modified in place.
    assert phase3_bundle_path.read_text(encoding="utf-8") == phase3_original_text

    # Merged results_bundle.json, report.md, and halo_controller.png were written cleanly.
    merged_bundle_path = out_dir / "results_bundle.json"
    report_md_path = out_dir / "report.md"
    halo_png_path = out_dir / "halo_controller.png"
    assert merged_bundle_path.is_file()
    assert report_md_path.is_file()
    assert halo_png_path.is_file()
    assert halo_png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    merged = json.loads(merged_bundle_path.read_text(encoding="utf-8"))
    assert "confirmatory_contrasts" in merged
    assert set(merged["halo_eval"]["splits"].keys()) == {
        "confirmatory",
        "ood_transfer",
        "kubricount_transfer",
    }
    assert len(merged["halo_controller"]["seed_evals"]) == 3
    assert merged["halo_controller"]["seed_evals"][0] == {
        "seed": 0,
        "base_sle": 0.025,
        "trained_sle": 0.015,
    }
    report_text = report_md_path.read_text(encoding="utf-8")
    assert "## Halo Async-GRPO Controller" in report_text
    assert "| 0 | 0.025000 | 0.015000 | -0.010000 |" in report_text

    # Without --base-eval-summary, seed_evals stays empty (zero fabricated metrics) and report still renders.
    out_dir_no_base = tmp_path / "phase4_eval_no_base"
    rc_no_base = run_phase4_halo.main(
        [
            "--benchmark-dir",
            str(bench_dir),
            "--phase3-bundle",
            str(phase3_bundle_path),
            "--output-dir",
            str(out_dir_no_base),
            "--config",
            str(CONFIG_PATH),
            "--eval-only",
            "--allow-partial",
        ]
    )
    assert rc_no_base == 0
    merged_no_base = json.loads((out_dir_no_base / "results_bundle.json").read_text(encoding="utf-8"))
    assert merged_no_base["halo_controller"]["seed_evals"] == []
    assert (out_dir_no_base / "halo_controller.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "## Halo Async-GRPO Controller" in (out_dir_no_base / "report.md").read_text(encoding="utf-8")


def test_runtime_imports_succeed_without_bpy_or_matplotlib() -> None:
    """Dataset verifier and Phase 4 trainer/evaluator helpers must import cleanly in halo:hopper without bpy or matplotlib."""
    code = (
        "import importlib.abc, sys\n"
        "BLOCKED = ('bpy', 'bmesh', 'matplotlib')\n"
        "class _Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.')[0]\n"
        "        if root in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'No module named {root!r}', name=root)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "from competition.temp_alloc.compute import run_phase4_halo  # noqa: F401\n"
        "from competition.temp_alloc.renderer import verify_dataset  # noqa: F401\n"
        "from competition.temp_alloc.halo_env import dataset_builder  # noqa: F401\n"
        "import importlib.util\n"
        "if importlib.util.find_spec('torch') is not None:\n"
        "    from competition.temp_alloc.halo_env import eval_controller  # noqa: F401\n"
        "print('IMPORTS_WITHOUT_OPTIONAL_DEPS_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Import check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "IMPORTS_WITHOUT_OPTIONAL_DEPS_OK" in proc.stdout
