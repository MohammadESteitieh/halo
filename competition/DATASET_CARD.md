# Halo temperature allocation 3D jar benchmark and KubriCount subset

Built for the White Circle Halo Competition.

This dataset backs our study of multi-turn temperature allocation for VLM object counting across synthetic 3D glass jars and out-of-distribution KubriCount transfer scenes.

## Dataset summary and splits

All scenes are disjoint across splits with zero shared seeds, geometries, or image hashes. Images are lossless 768x768 RGB PNGs with metadata stripped to prevent leakage.

| Split | Source | Scenes | Purpose |
| --- | --- | ---: | --- |
| `preflight` | Blender 4.3 Cycles | 10 | Temperature ladder calibration and fallback constant check |
| `dev_pilot` | Blender 4.3 Cycles | 30 | Exact combinatoric pilot replay over 126 multisets |
| `dev_val` | Blender 4.3 Cycles | 30 | Surrogate validation, `b_hat` calibration, and candidate freezing |
| `confirmatory` | Blender 4.3 Cycles | 100 | Preregistered confirmatory benchmark and 3-seed Halo eval |
| `ood_transfer` | Blender 4.3 Cycles | 40 | Out-of-distribution jar shapes and material transfer split |
| `halo_train` | Blender 4.3 Cycles | 120 | Async-GRPO controller training and validation split |
| `kubricount_transfer` | `liuchang666/KubriCount` | 50 | Real-render transfer subset normalized to 768x768 RGB |

## Verification ledger

Strict dataset validation passed via [verify_dataset.py](temp_alloc/renderer/verify_dataset.py) with `allow_partial=False`.

- Verified 330 of 330 benchmark jar PNGs and SHA-256 checksums across all six synthetic splits.
- Verified 50 of 50 KubriCount PNGs and SHA-256 checksums in `kubricount_transfer`.
- Confirmed zero PNG text or EXIF metadata leaks and zero cross-split duplicate hashes across all 384 packaged files.
- Built Halo text-only JSONLs via [dataset_builder.py](temp_alloc/halo_env/dataset_builder.py) with `--strict-counts`, producing 120 `halo_train`, 30 `dev_val`, and 100 `confirmatory` rows with `fallback_count = 89.3868`.

## Generation and usage

Regenerate jars with [render_jars.py](temp_alloc/renderer/render_jars.py), validate with [verify_dataset.py](temp_alloc/renderer/verify_dataset.py), and emit Halo JSONL files with [dataset_builder.py](temp_alloc/halo_env/dataset_builder.py). Every synthetic split enforces analytical signed-distance-field containment inside six procedural jar geometries before rendering in Blender 4.3 Cycles.

## License and attribution

- Synthetic jars are generated with Blender 4.3 `bpy` for the White Circle Halo Competition.
- The 50 transfer scenes derive from `liuchang666/KubriCount` level-1 test renders.
