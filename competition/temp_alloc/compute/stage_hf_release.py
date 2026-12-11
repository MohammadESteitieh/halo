"""Stage and verify local Hugging Face model, dataset, and Space bundles without uploading."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from competition.temp_alloc.analysis.build_hf_space import build_space

LOGGER = logging.getLogger(__name__)

EXPECTED_CKPT80_SHA256 = "e6d721da620512efd76a2ba5ec54df2451872d701c800d89c01b0e2988ed27ff"
EXPECTED_STEP432_SHA256 = "87941b5e14befbb4ec72c610577d6e71f3303c09f6ff69303dd5bec87dec3e11"

MODEL_CARD_FRONTMATTER = """---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
license: apache-2.0
tags:
  - white-circle-halo-competition
  - halo
  - async-grpo
  - lora
  - vlm-counting
  - tool-orchestration
---

"""

DATASET_CARD_FRONTMATTER = """---
license: cc-by-4.0
task_categories:
  - visual-question-answering
  - image-to-text
tags:
  - white-circle-halo-competition
  - object-counting
  - 3d-jars
  - kubricount
  - blender
---

"""

ALLOWED_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
OPTIONAL_TOKENIZER_FILES = ("chat_template.jinja", "tokenizer_config.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_adapter_dir(
    src_dir: Path,
    dst_dir: Path,
    *,
    expected_sha256: str | None = None,
    include_optional: bool = False,
) -> dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Any] = {}
    for name in ALLOWED_ADAPTER_FILES:
        src = src_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required adapter file: {src}")
        dst = dst_dir / name
        shutil.copy2(src, dst)
        file_sha = sha256_file(dst)
        if name == "adapter_model.safetensors" and expected_sha256 and file_sha != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {src}: expected {expected_sha256}, got {file_sha}"
            )
        staged[name] = {"bytes": dst.stat().st_size, "sha256": file_sha}
    if include_optional:
        for name in OPTIONAL_TOKENIZER_FILES:
            src = src_dir / name
            if src.is_file():
                dst = dst_dir / name
                shutil.copy2(src, dst)
                staged[name] = {"bytes": dst.stat().st_size, "sha256": sha256_file(dst)}
    return staged


def stage_release(
    *,
    repo_root: Path,
    output_dir: Path,
    ckpt80_dir: Path,
    step432_dir: Path | None,
    datasets_dir: Path,
    hf_namespace: str = "YOUR_HF_NAMESPACE",
    model_repo_name: str = "qwen3-4b-counting-orchestrator-lora",
    dataset_repo_name: str = "halo-counting-orchestrator-520",
    space_repo_name: str = "halo-counting-orchestrator-writeup",
    public_fork_url: str = "https://github.com/YOUR_HANDLE/halo",
    verify_expected_hashes: bool = True,
) -> dict[str, Any]:
    """Assemble local model, dataset, and static Space directories without any remote upload."""
    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(repo_root):
        raise ValueError(f"output_dir must sit outside the repository tree: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_stage = output_dir / "model"
    dataset_stage = output_dir / "dataset"
    space_stage = output_dir / "space"

    # 1. Stage flagship checkpoint-80 adapter at model repo root
    ckpt80_files = _copy_adapter_dir(
        ckpt80_dir,
        model_stage,
        expected_sha256=EXPECTED_CKPT80_SHA256 if verify_expected_hashes else None,
        include_optional=True,
    )
    model_card_text = (repo_root / "competition/MODEL_CARD.md").read_text(encoding="utf-8")
    (model_stage / "README.md").write_text(MODEL_CARD_FRONTMATTER + model_card_text, encoding="utf-8")

    step432_files: dict[str, Any] | None = None
    if step432_dir is not None:
        step432_files = _copy_adapter_dir(
            step432_dir,
            model_stage / "checkpoints" / "step-432",
            expected_sha256=EXPECTED_STEP432_SHA256 if verify_expected_hashes else None,
            include_optional=False,
        )

    # 2. Stage dataset card + archive + audit metadata
    dataset_stage.mkdir(parents=True, exist_ok=True)
    dataset_card_text = (repo_root / "competition/DATASET_CARD.md").read_text(encoding="utf-8")
    (dataset_stage / "README.md").write_text(DATASET_CARD_FRONTMATTER + dataset_card_text, encoding="utf-8")

    dataset_items: dict[str, Any] = {}
    archive_src = datasets_dir / "phase5_datasets.tar.gz"
    if archive_src.is_file():
        archive_dst = dataset_stage / "phase5_datasets.tar.gz"
        shutil.copy2(archive_src, archive_dst)
        dataset_items["phase5_datasets.tar.gz"] = {
            "bytes": archive_dst.stat().st_size,
            "sha256": sha256_file(archive_dst),
        }
    else:
        raise FileNotFoundError(f"Missing dataset archive: {archive_src}")

    audit_src = repo_root / "competition/results/phase5/leakage_and_neardup_audit.json"
    if audit_src.is_file():
        audit_dst = dataset_stage / "leakage_and_neardup_audit.json"
        shutil.copy2(audit_src, audit_dst)
        dataset_items["leakage_and_neardup_audit.json"] = {
            "bytes": audit_dst.stat().st_size,
            "sha256": sha256_file(audit_dst),
        }

    # Count verified unique PNG scenes if extracted folders exist beside archive
    extracted_pngs = len(set(datasets_dir.rglob("*.png")))

    # 3. Stage static Hugging Face Space
    model_repo_id = f"{hf_namespace}/{model_repo_name}"
    dataset_repo_id = f"{hf_namespace}/{dataset_repo_name}"
    space_repo_id = f"{hf_namespace}/{space_repo_name}"
    space_summary = build_space(
        repo_root=repo_root,
        output_dir=space_stage,
        repo_url=public_fork_url,
        model_url=f"https://huggingface.co/{model_repo_id}",
        dataset_url=f"https://huggingface.co/datasets/{dataset_repo_id}",
    )

    publish_commands = f"""# Review these commands carefully before executing after explicit team approval.
# Never run these automatically or after the Dec 13, 11:59 PM PT cutoff.

# 1. Create and upload public model adapter repo (checkpoint-80 at root, step-432 under checkpoints/step-432)
hf repo create {model_repo_id} --repo-type model
hf upload {model_repo_id} "{model_stage}" . --repo-type model

# 2. Create and upload public 520-scene dataset repo
hf repo create {dataset_repo_id} --repo-type dataset
hf upload {dataset_repo_id} "{dataset_stage}" . --repo-type dataset

# 3. Create and upload public static Space writeup
hf repo create {space_repo_id} --repo-type space --space-sdk static
hf upload {space_repo_id} "{space_stage}" . --repo-type space

# Resulting manifest fields for competition/submission.yaml:
#   finetune.checkpoint: "https://huggingface.co/{model_repo_id}"
#   finetune.dataset: "https://huggingface.co/datasets/{dataset_repo_id}"
#   finetune.eval_data: "https://huggingface.co/datasets/{dataset_repo_id}"
#   writeup: "https://huggingface.co/spaces/{space_repo_id}"
"""
    (output_dir / "PUBLISH_COMMANDS.txt").write_text(publish_commands, encoding="utf-8")

    manifest = {
        "local_only": True,
        "uploaded": False,
        "hf_namespace": hf_namespace,
        "model_repo_id": model_repo_id,
        "dataset_repo_id": dataset_repo_id,
        "space_repo_id": space_repo_id,
        "model_files": ckpt80_files,
        "step432_files": step432_files,
        "dataset_files": dataset_items,
        "extracted_png_count": extracted_pngs,
        "space": space_summary,
    }
    (output_dir / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Staged local release bundle at %s (uploaded=False)", output_dir)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--ckpt80-dir", type=Path, required=True)
    parser.add_argument("--step432-dir", type=Path, default=None)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hf-namespace", default="YOUR_HF_NAMESPACE")
    parser.add_argument("--model-repo-name", default="qwen3-4b-counting-orchestrator-lora")
    parser.add_argument("--dataset-repo-name", default="halo-counting-orchestrator-520")
    parser.add_argument("--space-repo-name", default="halo-counting-orchestrator-writeup")
    parser.add_argument("--public-fork-url", default="https://github.com/YOUR_HANDLE/halo")
    parser.add_argument("--skip-expected-hash-check", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    stage_release(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        ckpt80_dir=args.ckpt80_dir,
        step432_dir=args.step432_dir,
        datasets_dir=args.datasets_dir,
        hf_namespace=args.hf_namespace,
        model_repo_name=args.model_repo_name,
        dataset_repo_name=args.dataset_repo_name,
        space_repo_name=args.space_repo_name,
        public_fork_url=args.public_fork_url,
        verify_expected_hashes=not args.skip_expected_hash_check,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
