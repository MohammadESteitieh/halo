"""Deterministic disjoint split generator for the 3D jelly-bean jar benchmark."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from .geometries import ID_JAR_SHAPES, OOD_JAR_SHAPES, JarSpec

MASTER_SEED = 20261209
FILENAME_SALT = "halo-temp-alloc-v1"

SPLIT_SIZES: dict[str, int] = {
    "preflight": 10,
    "dev_pilot": 30,
    "dev_val": 30,
    "confirmatory": 100,
    "ood_transfer": 40,
    "halo_train": 120,
}

COUNT_STRATA: tuple[tuple[str, int, int], ...] = (
    ("low_count", 20, 55),
    ("mid_count", 56, 155),
    ("high_count", 156, 400),
)

OCCLUSION_TARGETS: tuple[str, ...] = ("low", "medium", "high")

_BASE_BEAN_SEMI_AXES: tuple[float, float, float] = (0.0095, 0.0056, 0.0052)
_PACKING_EFFICIENCY = 0.50

_SHAPE_DEFAULTS: dict[str, dict[str, float | str]] = {
    "cylinder_mason": {"aspect": 0.35, "neck_ratio": 0.82, "vol_factor": 0.91, "lid_type": "metal"},
    "wide_apothecary": {"aspect": 0.50, "neck_ratio": 0.78, "vol_factor": 0.87, "lid_type": "cork"},
    "tall_olive": {"aspect": 0.24, "neck_ratio": 0.88, "vol_factor": 0.94, "lid_type": "cork"},
    "hexagonal_prism": {"aspect": 0.35, "neck_ratio": 1.00, "vol_factor": 1.1026, "lid_type": "metal"},
    "tapered_bulb": {"aspect": 0.42, "neck_ratio": 0.66, "vol_factor": 0.74, "lid_type": "cork"},
    "square_biscuit": {"aspect": 0.38, "neck_ratio": 1.00, "vol_factor": 1.257, "lid_type": "metal"},
}


@dataclass(frozen=True)
class SceneConfig:
    """Complete deterministic configuration for rendering a single jar scene."""

    scene_id: str
    split: str
    seed: int
    image_filename: str
    style_group: str
    count_stratum: str
    target_count: int
    target_occlusion: str
    jar_spec: JarSpec
    bean_scale: float
    bean_semi_axes: tuple[float, float, float]
    fill_ratio: float
    opacity: float


def derive_scene_seed(master_seed: int, split: str, idx_in_split: int) -> int:
    """Derive a collision-free 31-bit deterministic integer seed per split item."""
    payload = f"{master_seed}:{split}:{idx_in_split}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def scene_image_filename(scene_id: str, salt: str = FILENAME_SALT) -> str:
    """Compute a non-leaking SHA-256 hex filename for a scene."""
    digest = hashlib.sha256(f"{salt}{scene_id}".encode()).hexdigest()[:16]
    return f"{digest}.png"


def _stratified_log_uniform_counts(
    rng: np.random.Generator,
    stratum_counts: dict[str, int],
) -> dict[str, list[int]]:
    """Sample log-uniform integer counts evenly across bins within each stratum."""
    sampled: dict[str, list[int]] = {}
    for name, lo, hi in COUNT_STRATA:
        n_items = stratum_counts[name]
        log_lo = math.log(lo - 0.49)
        log_hi = math.log(hi + 0.49)
        values: list[int] = []
        for idx in range(n_items):
            u = (idx + float(rng.random())) / max(n_items, 1)
            val = round(math.exp(log_lo + u * (log_hi - log_lo)))
            values.append(int(min(max(val, lo), hi)))
        rng.shuffle(values)
        sampled[name] = values
    return sampled


def _allocate_strata_counts(n_scenes: int) -> dict[str, int]:
    """Divide n_scenes evenly across the three log-uniform count strata."""
    base, rem = divmod(n_scenes, len(COUNT_STRATA))
    counts: dict[str, int] = {}
    for idx, (name, _, _) in enumerate(COUNT_STRATA):
        counts[name] = base + (1 if idx < rem else 0)
    return counts


def _build_jar_and_bean_params(
    target_count: int,
    jar_shape: str,
    target_occlusion: str,
    rng: np.random.Generator,
) -> tuple[JarSpec, float, tuple[float, float, float], float, float]:
    """Size jar geometry and bean parameters to fit target_count and span occlusion regimes."""
    shape_cfg = _SHAPE_DEFAULTS[jar_shape]
    base_aspect = float(shape_cfg["aspect"])
    neck_ratio = float(shape_cfg["neck_ratio"])
    vol_factor = float(shape_cfg["vol_factor"])
    lid_type = str(shape_cfg["lid_type"])

    if target_occlusion == "low":
        aspect = base_aspect * float(rng.uniform(0.74, 0.86))
        fill_ratio = float(rng.uniform(0.34, 0.48))
        bean_scale_pref = float(rng.uniform(1.06, 1.26))
        opacity = float(rng.uniform(0.66, 0.80))
    elif target_occlusion == "medium":
        aspect = base_aspect * float(rng.uniform(0.94, 1.06))
        fill_ratio = float(rng.uniform(0.50, 0.65))
        bean_scale_pref = float(rng.uniform(0.90, 1.06))
        opacity = float(rng.uniform(0.78, 0.90))
    else:
        aspect = base_aspect * float(rng.uniform(1.16, 1.32))
        fill_ratio = float(rng.uniform(0.68, 0.80))
        bean_scale_pref = float(rng.uniform(0.74, 0.88))
        opacity = float(rng.uniform(0.88, 1.00))

    v_bean_0 = (
        (4.0 / 3.0)
        * math.pi
        * _BASE_BEAN_SEMI_AXES[0]
        * _BASE_BEAN_SEMI_AXES[1]
        * _BASE_BEAN_SEMI_AXES[2]
    )
    v_bean_pref = v_bean_0 * (bean_scale_pref**3)
    v_cavity_req = (target_count * v_bean_pref) / (_PACKING_EFFICIENCY * fill_ratio)
    r_pref = (v_cavity_req * aspect / (vol_factor * math.pi)) ** (1.0 / 3.0)
    h_pref = r_pref / aspect

    target_height = float(rng.uniform(0.145, 0.210))
    scale = target_height / max(h_pref, 1e-6)
    bean_scale = bean_scale_pref * scale
    if bean_scale < 0.68:
        scale *= 0.68 / bean_scale
        bean_scale = 0.68
    elif bean_scale > 1.45:
        scale *= 1.45 / bean_scale
        bean_scale = 1.45

    inner_radius = r_pref * scale
    inner_height = h_pref * scale
    bean_axes = tuple(ax * bean_scale for ax in _BASE_BEAN_SEMI_AXES)

    min_mouth = max(0.020, 2.55 * bean_axes[0])
    actual_mouth = inner_radius * neck_ratio
    if actual_mouth < min_mouth:
        boost = min_mouth / max(actual_mouth, 1e-6)
        inner_radius *= boost
        inner_height *= boost

    rim_margin = max(0.005, 0.85 * bean_axes[2])
    inner_height += rim_margin

    jar_spec = JarSpec(
        shape=jar_shape,
        inner_radius=float(inner_radius),
        inner_height=float(inner_height),
        z_floor=0.006,
        wall_thickness=0.0035,
        neck_ratio=neck_ratio,
        corner_radius_ratio=0.24,
        rim_margin=float(rim_margin),
        wall_clearance=0.0003,
        lid_type=lid_type,
        lid_height=0.016,
    )
    return jar_spec, float(bean_scale), (bean_axes[0], bean_axes[1], bean_axes[2]), fill_ratio, opacity


def build_scene_configs(
    splits: tuple[str, ...] | list[str] | None = None,
    master_seed: int = MASTER_SEED,
) -> list[SceneConfig]:
    """Generate deterministic, disjoint SceneConfig entries across requested splits."""
    requested = tuple(SPLIT_SIZES.keys()) if splits is None else tuple(splits)
    for split in requested:
        if split not in SPLIT_SIZES:
            raise ValueError(f"Unknown split {split!r}; expected one of {tuple(SPLIT_SIZES.keys())}")

    configs: list[SceneConfig] = []
    seen_seeds: set[int] = set()
    seen_filenames: set[str] = set()

    for split in SPLIT_SIZES:
        n_scenes = SPLIT_SIZES[split]
        split_seed = derive_scene_seed(master_seed, f"split_table:{split}", 0)
        split_rng = np.random.default_rng(split_seed)
        stratum_counts = _allocate_strata_counts(n_scenes)
        sampled_counts = _stratified_log_uniform_counts(split_rng, stratum_counts)

        is_ood = split == "ood_transfer"
        shapes = OOD_JAR_SHAPES if is_ood else ID_JAR_SHAPES
        style_group = "ood_exotic" if is_ood else "id_vibrant"

        cells: list[tuple[str, int, str, str]] = []
        combos = [(s, occ) for s in shapes for occ in OCCLUSION_TARGETS]
        stratum_names: list[str] = []
        for s_name, s_n in stratum_counts.items():
            stratum_names.extend([s_name] * s_n)
        split_rng.shuffle(stratum_names)

        combo_order = (combos * ((n_scenes // len(combos)) + 1))[:n_scenes]
        split_rng.shuffle(combo_order)
        per_stratum_idx = {name: 0 for name, _, _ in COUNT_STRATA}

        for idx in range(n_scenes):
            stratum = stratum_names[idx]
            count_val = sampled_counts[stratum][per_stratum_idx[stratum]]
            per_stratum_idx[stratum] += 1
            jar_shape, target_occ = combo_order[idx]
            cells.append((stratum, count_val, jar_shape, target_occ))

        for idx_in_split, (stratum, target_count, jar_shape, target_occ) in enumerate(cells):
            scene_seed = derive_scene_seed(master_seed, split, idx_in_split)
            if scene_seed in seen_seeds:
                raise RuntimeError(f"Seed collision detected for {split}:{idx_in_split}")
            seen_seeds.add(scene_seed)

            scene_id = f"{split}_{idx_in_split:03d}"
            image_filename = scene_image_filename(scene_id)
            if image_filename in seen_filenames:
                raise RuntimeError(f"Filename hash collision detected for {scene_id}")
            seen_filenames.add(image_filename)

            if split not in requested:
                continue

            item_rng = np.random.default_rng(scene_seed)
            jar_spec, bean_scale, bean_axes, fill_ratio, opacity = _build_jar_and_bean_params(
                target_count=target_count,
                jar_shape=jar_shape,
                target_occlusion=target_occ,
                rng=item_rng,
            )

            configs.append(
                SceneConfig(
                    scene_id=scene_id,
                    split=split,
                    seed=scene_seed,
                    image_filename=image_filename,
                    style_group=style_group,
                    count_stratum=stratum,
                    target_count=target_count,
                    target_occlusion=target_occ,
                    jar_spec=jar_spec,
                    bean_scale=bean_scale,
                    bean_semi_axes=bean_axes,
                    fill_ratio=fill_ratio,
                    opacity=opacity,
                )
            )

    return configs
