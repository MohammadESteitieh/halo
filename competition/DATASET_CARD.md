# Halo 3D jar and KubriCount 520-scene counting benchmark

Built for the White Circle Halo Competition.

This dataset backs our study of temperature allocation and Halo Async-GRPO semantic tool orchestration for VLM object counting across 330 synthetic 3D glass jars and 190 KubriCount 2D scenes.

## Dataset summary and splits

All 520 scenes are disjoint across nine splits with zero shared scene IDs, Blender seeds, KubriCount source scenes, or image SHA-256 hashes. Every image is a lossless 768x768 RGB PNG with text and EXIF chunks stripped.

| Split | Source | Domain | Scenes | Purpose |
| --- | --- | --- | ---: | --- |
| `preflight` | Blender 4.3 Cycles | `jar_3d` | 10 | Temperature ladder calibration and fallback constant check |
| `dev_pilot` | Blender 4.3 Cycles | `jar_3d` | 30 | Combinatoric pilot replay over 126 multisets and CoT probe |
| `dev_val` | Blender 4.3 Cycles | `jar_3d` | 30 | Phase 3 surrogate validation and Phase 5 Stage A tool validation |
| `confirmatory` | Blender 4.3 Cycles | `jar_3d` | 100 | Held-out confirmatory benchmark for Phase 3, Phase 4, and Phase 5 |
| `ood_transfer` | Blender 4.3 Cycles | `jar_3d` | 40 | Held-out out-of-distribution jar shapes and materials |
| `halo_train` | Blender 4.3 Cycles | `jar_3d` | 120 | Phase 4 and Phase 5 Async-GRPO 3D jar training split |
| `kubri_train` | `liuchang666/KubriCount` (`train`) | `kubri_2d` | 120 | Phase 5 Async-GRPO 2D KubriCount training split |
| `kubri_dev_val` | `liuchang666/KubriCount` (`train`) | `kubri_2d` | 20 | Phase 5 Stage A 2D tool validation split |
| `kubricount_transfer` | `liuchang666/KubriCount` (`testA`/`testB`) | `kubri_2d` | 50 | Held-out 2D transfer split with 25 `testA` and 25 `testB` scenes |

Phase 5 combines `halo_train` and `kubri_train` into 240 balanced training prompts in `orchestrator_train.jsonl`, and combines `dev_val` and `kubri_dev_val` into 50 Stage A validation prompts in `orchestrator_dev_val.jsonl`. All three held-out evaluation splits (`confirmatory`, `ood_transfer`, and `kubricount_transfer`, totaling 190 scenes) remain untouched during training, tool selection, and scalar offset fitting.

## Verification and near-duplicate audit

Strict file validation passed via [verify_dataset.py](temp_alloc/renderer/verify_dataset.py) with `allow_partial=False`, and cross-split overlap and perceptual near-duplicate checks passed via [audit_near_duplicates.py](temp_alloc/analysis/audit_near_duplicates.py) with full output recorded in [leakage_and_neardup_audit.json](results/phase5/leakage_and_neardup_audit.json).

- Exact identity and metadata: 520 of 520 unique scene IDs, 520 of 520 unique on-disk SHA-256 checksums with zero manifest mismatches, 330 of 330 unique Blender RNG seeds, 190 of 190 unique KubriCount source scenes, zero PNG `tEXt`, `iTXt`, `zTXt`, or `eXIf` metadata chunks, and zero resolution or color-mode mismatches.
- Upstream KubriCount split separation: all 120 `kubri_train` scenes and all 20 `kubri_dev_val` scenes draw strictly from upstream `train`, while all 50 `kubricount_transfer` scenes draw strictly from upstream `testA` (25) and `testB` (25).
- Perceptual near-duplicate audit across all 45,600 train-versus-held-out pairs and 112,600 total cross-split pairs: zero full-frame 16x16 RGB cosine hits at `>= 0.99`, zero central-crop 32x32 RGB cosine hits at `>= 0.99`, and zero joint near-duplicates.
- On `kubri_2d` train-versus-held-out (6,000 pairs), minimum 64-bit dHash Hamming distance is 13 bits, maximum full-frame RGB cosine is `0.791968`, and maximum center-crop cosine is `0.641597`.
- On `jar_3d` train-versus-held-out (16,800 pairs), low-resolution full-frame dHash reflects the shared studio backdrop and jar silhouette (`min = 0`), while the jar interior crop `[256:640, 224:544]` stays below `0.815884` RGB cosine across every pair and every scene has an independent Blender seed and bean count.
- Domain fallback priors fitted strictly on training data are `92.9785` for `jar_3d` (`halo_train`) and `41.0000` for `kubri_2d` (`kubri_train`) in Phase 5, and `89.3868` (`dev_pilot`) in Phase 3 and Phase 4.

## Generation and usage

Regenerate synthetic jars with [render_jars.py](temp_alloc/renderer/render_jars.py), validate with [verify_dataset.py](temp_alloc/renderer/verify_dataset.py), build Phase 4 JSONLs with [dataset_builder.py](temp_alloc/halo_env/dataset_builder.py), and build Phase 5 orchestrator JSONLs with [orchestrator_dataset.py](temp_alloc/halo_env/orchestrator_dataset.py). Every synthetic jar enforces analytical signed-distance-field containment inside six procedural jar geometries before rendering in Blender 4.3 Cycles. The 306.2 MiB `phase5_datasets.tar.gz` archive (SHA-256 `0a8b5d4de4f457ae6107e33a7db71fa1c14b991e926db79afc60fb9778241385`) and `leakage_and_neardup_audit.json` are published at `https://huggingface.co/datasets/Riseify/halo-counting-orchestrator-520`.

## License and attribution

- Synthetic jars are generated with Blender 4.3 `bpy` for the White Circle Halo Competition.
- The 190 2D scenes derive from `liuchang666/KubriCount` level-1 `train`, `testA`, and `testB` renders.
