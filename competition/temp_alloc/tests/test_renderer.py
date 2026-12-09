"""Unit and headless Blender smoke tests for the 3D jelly-bean jar renderer."""

import hashlib
import json
import math
import re
from pathlib import Path

import bpy
import numpy as np
import pytest
from PIL import Image

from ..renderer.geometries import (
    ALL_JAR_SHAPES,
    ID_JAR_SHAPES,
    OOD_JAR_SHAPES,
    JarSpec,
    build_bean_template_mesh,
    build_jar_mesh,
    cavity_bounds,
    cavity_sdf,
)
from ..renderer.render_jars import (
    _apply_strict_containment_gate,
    render_benchmark,
)
from ..renderer.splits import (
    SPLIT_SIZES,
    build_scene_configs,
    scene_image_filename,
)

_FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "true_count",
        "target_count",
        "spawned_count",
        "removed_count",
        "visible_count",
        "visible_fraction",
        "occlusion_regime",
        "target_occlusion",
        "jar_shape",
        "style_group",
        "seed",
        "jar_spec",
    }
)


@pytest.mark.parametrize("shape", ALL_JAR_SHAPES)
def test_analytical_sdf_containment_accuracy(shape: str) -> None:
    """Verify SDF signs and boundary distances for interior, wall-clipping, and exterior points."""
    spec = JarSpec(
        shape=shape,
        inner_radius=0.050,
        inner_height=0.160,
        z_floor=0.006,
        neck_ratio=1.0 if shape in ("hexagonal_prism", "square_biscuit") else 0.80,
    )
    z_floor, z_rim = cavity_bounds(spec)
    assert math.isclose(z_floor, 0.006)
    assert math.isclose(z_rim, 0.166)

    mid_z = z_floor + 0.32 * spec.inner_height
    pts = np.array(
        [
            [0.0, 0.0, mid_z],
            [0.0, 0.0, z_floor],
            [0.0, 0.0, z_rim],
            [0.0, 0.0, z_floor - 0.004],
            [0.0, 0.0, z_rim + 0.005],
            [spec.inner_radius * 1.50, 0.0, mid_z],
            [0.0, spec.inner_radius * 1.50, mid_z],
        ],
        dtype=np.float64,
    )
    vals = cavity_sdf(pts, spec)
    assert vals[0] < -0.02
    assert math.isclose(float(vals[1]), 0.0, abs_tol=1e-7)
    assert math.isclose(float(vals[2]), 0.0, abs_tol=1e-7)
    assert math.isclose(float(vals[3]), 0.004, abs_tol=1e-6)
    assert math.isclose(float(vals[4]), 0.005, abs_tol=1e-6)
    assert vals[5] > 0.01
    assert vals[6] > 0.01

    if shape == "hexagonal_prism":
        face_pt = np.array([[0.0, spec.inner_radius, mid_z]], dtype=np.float64)
        assert math.isclose(float(cavity_sdf(face_pt, spec)[0]), 0.0, abs_tol=1e-7)
        circum = spec.inner_radius / math.cos(math.pi / 6.0)
        corner_pt = np.array([[circum, 0.0, mid_z]], dtype=np.float64)
        assert math.isclose(float(cavity_sdf(corner_pt, spec)[0]), 0.0, abs_tol=1e-7)
    elif shape == "square_biscuit":
        flat_pt = np.array([[spec.inner_radius, 0.0, mid_z]], dtype=np.float64)
        assert math.isclose(float(cavity_sdf(flat_pt, spec)[0]), 0.0, abs_tol=1e-7)
        corner_outer = np.array([[spec.inner_radius, spec.inner_radius, mid_z]], dtype=np.float64)
        assert float(cavity_sdf(corner_outer, spec)[0]) > 0.0


@pytest.mark.parametrize("shape", ALL_JAR_SHAPES)
def test_jar_mesh_inner_cavity_matches_sdf(shape: str) -> None:
    """Confirm inner glass wall vertices lie on the zero-level set and outer vertices lie outside."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    spec = JarSpec(
        shape=shape,
        inner_radius=0.045,
        inner_height=0.140,
        z_floor=0.006,
        neck_ratio=1.0 if shape in ("hexagonal_prism", "square_biscuit") else 0.78,
    )
    jar_obj = build_jar_mesh(spec, name=f"TestJar_{shape}")
    verts = np.array([v.co[:] for v in jar_obj.data.vertices], dtype=np.float64)
    in_cavity_z = (verts[:, 2] >= spec.z_floor - 1e-6) & (verts[:, 2] <= spec.z_rim + 1e-6)
    cavity_verts = verts[in_cavity_z]
    sdf_vals = cavity_sdf(cavity_verts, spec)
    assert np.min(sdf_vals) >= -1e-6
    assert np.any(np.abs(sdf_vals) < 1e-6)
    # Inner side-wall vertices must all lie on the zero-level SDF (catches rotational mismatches).
    wall_verts = cavity_verts[np.abs(sdf_vals) < spec.wall_thickness * 0.5]
    wall_radial = wall_verts[(wall_verts[:, 0] ** 2 + wall_verts[:, 1] ** 2) > 1e-8]
    assert len(wall_radial) > 0
    assert np.max(np.abs(cavity_sdf(wall_radial, spec))) < 1e-6


def test_split_disjointness_stratification_and_filenames() -> None:
    """Verify 330 disjoint scenes, OOD isolation, count strata, and non-leaking filenames."""
    configs = build_scene_configs()
    assert len(configs) == sum(SPLIT_SIZES.values()) == 330

    per_split_counts: dict[str, int] = {}
    scene_ids: set[str] = set()
    seeds: set[int] = set()
    filenames: set[str] = set()

    for cfg in configs:
        per_split_counts[cfg.split] = per_split_counts.get(cfg.split, 0) + 1
        scene_ids.add(cfg.scene_id)
        seeds.add(cfg.seed)
        filenames.add(cfg.image_filename)

        assert 20 <= cfg.target_count <= 400
        assert re.fullmatch(r"[0-9a-f]{16}\.png", cfg.image_filename)
        assert cfg.image_filename == scene_image_filename(cfg.scene_id)
        for token in (cfg.split, cfg.jar_spec.shape, cfg.target_occlusion):
            assert token not in cfg.image_filename

        if cfg.split == "ood_transfer":
            assert cfg.jar_spec.shape in OOD_JAR_SHAPES
            assert cfg.style_group == "ood_exotic"
        else:
            assert cfg.jar_spec.shape in ID_JAR_SHAPES
            assert cfg.style_group == "id_vibrant"

    assert per_split_counts == SPLIT_SIZES
    assert len(scene_ids) == 330
    assert len(seeds) == 330
    assert len(filenames) == 330

    strata_seen = {cfg.count_stratum for cfg in configs}
    assert strata_seen == {"low_count", "mid_count", "high_count"}
    occlusions_seen = {cfg.target_occlusion for cfg in configs}
    assert occlusions_seen == {"low", "medium", "high"}
    shapes_seen = {cfg.jar_spec.shape for cfg in configs}
    assert shapes_seen == set(ALL_JAR_SHAPES)


def test_strict_containment_gate_rejects_escaped_and_clipped_beans() -> None:
    """Ensure beans outside SDF, clipping walls, or above z_rim - margin are deleted."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    spec = JarSpec(
        shape="cylinder_mason",
        inner_radius=0.045,
        inner_height=0.140,
        z_floor=0.006,
        rim_margin=0.006,
        wall_clearance=0.0003,
    )
    bean_mesh = build_bean_template_mesh("GateBean", 0.009, 0.0055, 0.005)
    local_verts = np.array([v.co[:] for v in bean_mesh.vertices], dtype=np.float64)

    positions = [
        ("inside_valid", (0.0, 0.0, 0.040)),
        ("wall_clip", (0.043, 0.0, 0.040)),
        ("above_margin", (0.0, 0.0, spec.z_rim - 0.004)),
        ("outside_jar", (0.090, 0.0, 0.040)),
    ]
    beans = []
    for name, loc in positions:
        obj = bpy.data.objects.new(name, bean_mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = loc
        beans.append((obj, local_verts))
    bpy.context.view_layer.update()

    retained, removed_count = _apply_strict_containment_gate(beans, spec)
    assert removed_count == 3
    assert [obj.name for obj in retained] == ["inside_valid"]


def test_headless_one_jar_smoke_render_and_resume(tmp_path: Path) -> None:
    """Render one real jar with Cycles and verify PNG integrity, counts, raycast, and manifest split."""
    records = render_benchmark(output_dir=tmp_path, splits=["preflight"], limit=1)
    assert len(records) == 1
    priv_rec = records[0]

    assert priv_rec["true_count"] > 0
    assert priv_rec["true_count"] + priv_rec["removed_count"] == priv_rec["spawned_count"]
    assert 1 <= priv_rec["visible_count"] <= priv_rec["true_count"]
    assert 0.0 < priv_rec["visible_fraction"] <= 1.0
    assert priv_rec["occlusion_regime"] in ("low", "medium", "high")

    public_path = tmp_path / "public_inference_index.jsonl"
    private_path = tmp_path / "private_scene_manifest.jsonl"
    assert public_path.exists()
    assert private_path.exists()

    pub_rows = [json.loads(line) for line in public_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    priv_rows = [json.loads(line) for line in private_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(pub_rows) == 1
    assert len(priv_rows) == 1

    pub_rec = pub_rows[0]
    assert set(pub_rec.keys()) == {"scene_id", "split", "image_path", "image_sha256", "width", "height"}
    assert _FORBIDDEN_PUBLIC_KEYS.isdisjoint(pub_rec.keys())
    assert pub_rec["width"] == 768
    assert pub_rec["height"] == 768

    img_file = tmp_path / pub_rec["image_path"]
    assert img_file.exists()
    assert re.fullmatch(r"images/[0-9a-f]{16}\.png", pub_rec["image_path"])
    assert hashlib.sha256(img_file.read_bytes()).hexdigest() == pub_rec["image_sha256"] == priv_rec["image_sha256"]

    with Image.open(img_file) as img:
        assert img.size == (768, 768)
        assert img.mode == "RGB"
        assert not img.text
        assert not any(k.lower() in ("exif", "software", "date", "comment") for k in img.info)

    resumed = render_benchmark(
        output_dir=tmp_path,
        splits=["preflight"],
        scene_id=str(priv_rec["scene_id"]),
        resume=True,
    )
    assert resumed == []
