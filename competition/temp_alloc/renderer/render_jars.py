"""Headless Cycles Metal 3D jar physics simulator, raycast visibility counter, and PNG renderer."""

import argparse
import hashlib
import json
import logging
import math
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import bpy

# isort: split
import bmesh
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector
from PIL import Image, PngImagePlugin

from .geometries import (
    JarSpec,
    build_bean_template_mesh,
    build_funnel_mesh,
    build_jar_mesh,
    build_jar_physics_proxy,
    build_lid_mesh,
    cavity_sdf,
    create_bean_palette_materials,
    create_glass_material,
    create_lid_material,
)
from .splits import SPLIT_SIZES, SceneConfig, build_scene_configs

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("/tmp/halo_temp_alloc_data/benchmark")
IMAGE_WIDTH = 768
IMAGE_HEIGHT = 768
CAMERA_LENS_MM = 35.0
CAMERA_SENSOR_WIDTH_MM = 36.0
CAMERA_ELEVATION_DEG = 15.0
CAMERA_VERTICAL_FILL = 0.70
DEFAULT_CYCLES_SAMPLES = 48
SIMULATION_FPS = 24
SUBSTEPS_PER_FRAME = 10
SOLVER_ITERATIONS = 20
COLLISION_MARGIN = 0.001
MAX_SETTLE_FRAMES = 180
MIN_SETTLE_FRAMES = 32
SETTLE_DISPLACEMENT_EPS = 0.00035
SETTLE_MEAN_DISPLACEMENT_EPS = 0.00009
SETTLE_CONSECUTIVE_FRAMES = 6
RAYCAST_GRID_SIZE = 7
MIN_VISIBLE_RAY_HITS = 2


def configure_cycles_render(scene: bpy.types.Scene, samples: int = DEFAULT_CYCLES_SAMPLES) -> str:
    """Configure headless Cycles with Metal GPU (if available) and OpenImageDenoise."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    selected_backend = "CPU"

    candidate_types = ("METAL",) if sys.platform == "darwin" else ("OPTIX", "CUDA")
    for backend in candidate_types:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_devices = [dev for dev in prefs.devices if dev.type == backend]
            if gpu_devices:
                for dev in prefs.devices:
                    dev.use = dev.type == backend
                scene.cycles.device = "GPU"
                selected_backend = backend
                break
        except (RuntimeError, TypeError, ValueError):
            continue

    if selected_backend == "CPU":
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 12
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 12
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.sample_clamp_indirect = 10.0

    scene.render.resolution_x = IMAGE_WIDTH
    scene.render.resolution_y = IMAGE_HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_stamp = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    return selected_backend


def _build_studio_backdrop_and_lights(scene: bpy.types.Scene, jar_spec: JarSpec) -> bpy.types.Object:
    """Create a seamless neutral studio backdrop and soft three-point area lighting."""
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    bg_node.inputs["Color"].default_value = (0.42, 0.43, 0.45, 1.0)
    bg_node.inputs["Strength"].default_value = 0.52

    bm = bmesh.new()
    y_profile = [-1.4, -0.5, 0.0, 0.28, 0.45, 0.65, 0.85, 1.05, 1.20]
    z_profile = [0.0, 0.0, 0.0, 0.0, 0.04, 0.16, 0.42, 0.82, 1.30]
    rows: list[list[bmesh.types.BMVert]] = []
    for y_val, z_val in zip(y_profile, z_profile, strict=True):
        rows.append([bm.verts.new((x_val, y_val, z_val)) for x_val in (-1.6, -0.5, 0.0, 0.5, 1.6)])
    for r_idx in range(len(rows) - 1):
        for c_idx in range(len(rows[0]) - 1):
            bm.faces.new(
                (rows[r_idx][c_idx], rows[r_idx][c_idx + 1], rows[r_idx + 1][c_idx + 1], rows[r_idx + 1][c_idx])
            )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for face in bm.faces:
        face.smooth = True

    backdrop_mesh = bpy.data.meshes.new("StudioBackdropMesh")
    bm.to_mesh(backdrop_mesh)
    bm.free()
    backdrop = bpy.data.objects.new("StudioBackdrop", backdrop_mesh)
    bpy.context.collection.objects.link(backdrop)

    bg_mat = bpy.data.materials.new("StudioBackdropMat")
    bg_mat.use_nodes = True
    bsdf = bg_mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.56, 0.56, 0.55, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Specular IOR Level"].default_value = 0.12
    backdrop.data.materials.append(bg_mat)

    target = Vector((0.0, 0.0, jar_spec.z_rim * 0.52))
    light_specs = [
        ("KeyLight", Vector((-0.55, -0.65, 0.58)), 40.0, 0.72, (1.0, 0.98, 0.95)),
        ("FillLight", Vector((0.62, -0.52, 0.34)), 14.0, 0.92, (0.94, 0.97, 1.0)),
        ("RimLight", Vector((0.12, 0.48, 0.60)), 26.0, 0.65, (1.0, 1.0, 1.0)),
    ]
    for name, pos, energy, size, color in light_specs:
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.shape = "RECTANGLE"
        light_data.size = size
        light_data.size_y = size * 0.85
        light_data.energy = energy
        light_data.color = color
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        bpy.context.collection.objects.link(light_obj)
        light_obj.location = pos
        direction = (target - pos).normalized()
        light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    return backdrop


def _add_passive_rigid_body(obj: bpy.types.Object, friction: float = 0.35, restitution: float = 0.05) -> None:
    """Attach a passive mesh rigid-body collider with configured collision margin."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.rigidbody.object_add(type="PASSIVE")
    rb = obj.rigid_body
    rb.collision_shape = "MESH"
    rb.collision_margin = COLLISION_MARGIN
    rb.use_margin = True
    rb.friction = friction
    rb.restitution = restitution


def _compute_spawn_transforms(
    scene_cfg: SceneConfig,
    rng: np.random.Generator,
) -> list[tuple[Vector, Euler, float]]:
    """Generate non-overlapping stratified bean spawn transforms inside the drop funnel."""
    jar_spec = scene_cfg.jar_spec
    r_bot = jar_spec.mouth_radius * 0.84
    r_top = max(jar_spec.inner_radius * 1.50, r_bot * 1.85)
    z_bot = jar_spec.z_rim + 0.004
    funnel_h = max(0.24, jar_spec.inner_height * 1.4)

    max_half = max(scene_cfg.bean_semi_axes) * 1.06
    spacing = 2.08 * max_half
    z_step = 2.08 * max_half

    placements: list[tuple[Vector, Euler, float]] = []
    layer_idx = 0
    while len(placements) < scene_cfg.target_count:
        z_layer = z_bot + max_half + layer_idx * z_step
        frac = min(max((z_layer - z_bot) / funnel_h, 0.0), 1.0)
        r_avail = (r_bot + (r_top - r_bot) * frac) - 1.15 * max_half
        r_avail = max(r_avail, 0.002)

        layer_pts: list[tuple[float, float]] = []
        n_steps = max(1, int(math.floor(r_avail / spacing)))
        for ix in range(-n_steps, n_steps + 1):
            for iy in range(-n_steps, n_steps + 1):
                px = ix * spacing + float(rng.uniform(-0.08 * spacing, 0.08 * spacing))
                py = iy * spacing + float(rng.uniform(-0.08 * spacing, 0.08 * spacing))
                if math.hypot(px, py) <= r_avail:
                    layer_pts.append((px, py))

        if not layer_pts:
            layer_pts.append((0.0, 0.0))

        rng.shuffle(layer_pts)
        for px, py in layer_pts:
            if len(placements) >= scene_cfg.target_count:
                break
            pz = z_layer + float(rng.uniform(-0.05 * z_step, 0.05 * z_step))
            rot = Euler(tuple(float(rng.uniform(0.0, 2.0 * math.pi)) for _ in range(3)), "XYZ")
            scale_jitter = float(rng.uniform(0.94, 1.06))
            placements.append((Vector((px, py, pz)), rot, scale_jitter))
        layer_idx += 1

    return placements


def _simulate_and_settle_beans(
    scene: bpy.types.Scene,
    scene_cfg: SceneConfig,
    rng: np.random.Generator,
) -> tuple[list[tuple[bpy.types.Object, np.ndarray]], int]:
    """Drop jelly beans through a funnel collider and step rigid-body physics until settled."""
    jar_spec = scene_cfg.jar_spec
    placements = _compute_spawn_transforms(scene_cfg, rng)
    max_spawn_z = max(pos.z for pos, _, _ in placements)

    jar_proxy = build_jar_physics_proxy(jar_spec, name="JarPhysicsProxy")
    jar_proxy.hide_render = True

    funnel_h_needed = max(0.24, jar_spec.inner_height * 1.4, (max_spawn_z - jar_spec.z_rim) + 0.04)
    funnel_obj = build_funnel_mesh(jar_spec, name="DropFunnel", funnel_height=funnel_h_needed)
    funnel_obj.hide_render = True
    bpy.context.view_layer.update()

    bpy.ops.rigidbody.world_add()
    rw = scene.rigidbody_world
    scene.render.fps = SIMULATION_FPS
    rw.substeps_per_frame = SUBSTEPS_PER_FRAME
    rw.solver_iterations = SOLVER_ITERATIONS
    rw.use_split_impulse = True
    rw.point_cache.frame_start = 1
    rw.point_cache.frame_end = MAX_SETTLE_FRAMES
    scene.frame_start = 1
    scene.frame_end = MAX_SETTLE_FRAMES

    _add_passive_rigid_body(jar_proxy, friction=0.38, restitution=0.02)
    _add_passive_rigid_body(funnel_obj, friction=0.08, restitution=0.02)

    rx, ry, rz = scene_cfg.bean_semi_axes
    materials = create_bean_palette_materials(scene_cfg.style_group, scene_cfg.opacity, rng)
    bean_templates = [
        build_bean_template_mesh(f"BeanTemplate_{idx}", rx, ry, rz, bend=0.22 + 0.03 * idx) for idx in range(3)
    ]
    for mesh in bean_templates:
        mesh.materials.append(materials[0])
    template_local_verts = [
        np.array([v.co[:] for v in mesh.vertices], dtype=np.float64) for mesh in bean_templates
    ]

    beans: list[tuple[bpy.types.Object, np.ndarray]] = []
    for idx, (loc, rot, s_jitter) in enumerate(placements):
        tmpl_idx = idx % len(bean_templates)
        bean_obj = bpy.data.objects.new(f"Bean_{idx:04d}", bean_templates[tmpl_idx])
        bpy.context.collection.objects.link(bean_obj)
        bean_obj.location = loc
        bean_obj.rotation_euler = rot
        bean_obj.scale = (s_jitter, s_jitter, s_jitter)
        mat_idx = int(rng.integers(0, len(materials)))
        bean_obj.material_slots[0].link = "OBJECT"
        bean_obj.material_slots[0].material = materials[mat_idx]
        beans.append((bean_obj, template_local_verts[tmpl_idx]))

    bpy.ops.object.select_all(action="DESELECT")
    for bean_obj, _ in beans:
        bean_obj.select_set(True)
    bpy.context.view_layer.objects.active = beans[0][0]
    bpy.ops.rigidbody.objects_add(type="ACTIVE")
    for bean_obj, _ in beans:
        rb = bean_obj.rigid_body
        rb.collision_shape = "CONVEX_HULL"
        rb.collision_margin = COLLISION_MARGIN
        rb.use_margin = True
        rb.friction = 0.40
        rb.restitution = 0.02
        rb.linear_damping = 0.28
        rb.angular_damping = 0.42

    prev_positions: np.ndarray | None = None
    settled_streak = 0
    final_frame = 1

    for frame in range(1, MAX_SETTLE_FRAMES + 1):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        cur_positions = np.array(
            [bean_obj.evaluated_get(depsgraph).matrix_world.translation[:] for bean_obj, _ in beans],
            dtype=np.float64,
        )
        final_frame = frame
        if prev_positions is not None and frame >= MIN_SETTLE_FRAMES:
            disps = np.linalg.norm(cur_positions - prev_positions, axis=1)
            max_disp = float(np.max(disps))
            mean_disp = float(np.mean(disps))
            fraction_inside_z = float(np.mean(cur_positions[:, 2] <= jar_spec.z_rim))
            if (
                max_disp < SETTLE_DISPLACEMENT_EPS
                and mean_disp < SETTLE_MEAN_DISPLACEMENT_EPS
                and fraction_inside_z >= 0.98
            ):
                settled_streak += 1
                if settled_streak >= SETTLE_CONSECUTIVE_FRAMES:
                    break
            else:
                settled_streak = 0
        prev_positions = cur_positions

    depsgraph = bpy.context.evaluated_depsgraph_get()
    for bean_obj, _ in beans:
        bean_obj.matrix_world = bean_obj.evaluated_get(depsgraph).matrix_world.copy()

    bpy.ops.rigidbody.world_remove()
    bpy.data.objects.remove(funnel_obj, do_unlink=True)
    bpy.data.objects.remove(jar_proxy, do_unlink=True)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    return beans, final_frame


def _apply_strict_containment_gate(
    beans: list[tuple[bpy.types.Object, np.ndarray]],
    jar_spec: JarSpec,
) -> tuple[list[bpy.types.Object], int]:
    """Keep only beans whose centroid and every world vertex lie strictly inside the SDF cavity."""
    retained: list[bpy.types.Object] = []
    removed_count = 0
    z_min = jar_spec.z_floor + jar_spec.wall_clearance
    z_max = jar_spec.z_rim - jar_spec.rim_margin

    for bean_obj, local_verts in beans:
        mat = np.asarray(bean_obj.matrix_world, dtype=np.float64)
        world_verts = local_verts @ mat[:3, :3].T + mat[:3, 3]
        centroid = world_verts.mean(axis=0, keepdims=True)
        check_pts = np.vstack([centroid, world_verts])

        sdf_vals = cavity_sdf(check_pts, jar_spec)
        in_sdf = bool(np.all(sdf_vals <= -jar_spec.wall_clearance))
        in_z = bool(np.all((check_pts[:, 2] >= z_min) & (check_pts[:, 2] <= z_max)))

        if in_sdf and in_z:
            retained.append(bean_obj)
        else:
            bpy.data.objects.remove(bean_obj, do_unlink=True)
            removed_count += 1

    bpy.context.view_layer.update()
    return retained, removed_count


def _setup_autoframed_camera(
    scene: bpy.types.Scene,
    jar_obj: bpy.types.Object,
    lid_obj: bpy.types.Object,
) -> bpy.types.Object:
    """Create a 35mm camera at 15-deg elevation framed so jar + lid span ~70% vertical height."""
    cam_data = bpy.data.cameras.new("RenderCam")
    cam_data.lens = CAMERA_LENS_MM
    cam_data.sensor_width = CAMERA_SENSOR_WIDTH_MM
    cam_data.sensor_fit = "AUTO"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("RenderCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    pts_list: list[np.ndarray] = []
    for obj in (jar_obj, lid_obj):
        mat = np.asarray(obj.matrix_world, dtype=np.float64)
        verts = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float64)
        pts_list.append(verts @ mat[:3, :3].T + mat[:3, 3])
    all_pts = np.vstack(pts_list)

    elev = math.radians(CAMERA_ELEVATION_DEG)
    u_cam = np.array([0.0, -math.cos(elev), math.sin(elev)], dtype=np.float64)
    e_up = np.array([0.0, math.sin(elev), math.cos(elev)], dtype=np.float64)
    half_tan = (CAMERA_SENSOR_WIDTH_MM * 0.5) / CAMERA_LENS_MM

    z_mid = float(0.5 * (all_pts[:, 2].min() + all_pts[:, 2].max()))
    dist = 0.70

    for _ in range(16):
        target = np.array([0.0, 0.0, z_mid], dtype=np.float64)
        rel = all_pts - target[None, :]
        y_cam = rel @ e_up
        z_depth = np.maximum(dist - (rel @ u_cam), 1e-4)
        v_norm = y_cam / (z_depth * half_tan)
        span = float(v_norm.max() - v_norm.min())
        target_span = 2.0 * CAMERA_VERTICAL_FILL
        dist *= span / max(target_span, 1e-6)
        v_center = 0.5 * float(v_norm.max() + v_norm.min())
        z_mid += (v_center * dist * half_tan) / max(math.cos(elev), 1e-6) * 0.6

    target_vec = Vector((0.0, 0.0, z_mid))
    cam_obj.location = target_vec + Vector(tuple(dist * u_cam))
    cam_obj.rotation_euler = Vector(tuple(-u_cam)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    return cam_obj


def _compute_raycast_visibility(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    retained_beans: list[bpy.types.Object],
    jar_obj: bpy.types.Object,
    backdrop_obj: bpy.types.Object,
) -> tuple[int, float, str]:
    """Cast camera rays across each bean's projected bounds, ignoring outer glass shell."""
    if not retained_beans:
        return 0, 0.0, "high"

    jar_obj.hide_viewport = True
    backdrop_obj.hide_viewport = True
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()

    cam_origin = cam_obj.matrix_world.translation.copy()
    frame = cam_obj.data.view_frame(scene=scene)
    bot_right = cam_obj.matrix_world @ frame[1]
    bot_left = cam_obj.matrix_world @ frame[2]
    top_left = cam_obj.matrix_world @ frame[3]
    du = bot_right - bot_left
    dv = top_left - bot_left

    grid_t = np.linspace(0.05, 0.95, RAYCAST_GRID_SIZE)
    visible_count = 0

    for bean_obj in retained_beans:
        mat = np.asarray(bean_obj.matrix_world, dtype=np.float64)
        verts = np.array([v.co[:] for v in bean_obj.data.vertices], dtype=np.float64)
        world_verts = verts @ mat[:3, :3].T + mat[:3, 3]
        uvs = np.array(
            [world_to_camera_view(scene, cam_obj, Vector(tuple(pt)))[:2] for pt in world_verts],
            dtype=np.float64,
        )
        u_min = float(np.clip(uvs[:, 0].min(), 0.0, 1.0))
        u_max = float(np.clip(uvs[:, 0].max(), 0.0, 1.0))
        v_min = float(np.clip(uvs[:, 1].min(), 0.0, 1.0))
        v_max = float(np.clip(uvs[:, 1].max(), 0.0, 1.0))
        if u_max <= u_min or v_max <= v_min:
            continue

        direct_hits = 0
        for tu in grid_t:
            u = u_min + float(tu) * (u_max - u_min)
            for tv in grid_t:
                v = v_min + float(tv) * (v_max - v_min)
                world_pt = bot_left + u * du + v * dv
                direction = (world_pt - cam_origin).normalized()
                hit, _loc, _norm, _idx, hit_obj, _mat = scene.ray_cast(depsgraph, cam_origin, direction)
                if hit and hit_obj == bean_obj:
                    direct_hits += 1
                    if direct_hits >= MIN_VISIBLE_RAY_HITS:
                        break
            if direct_hits >= MIN_VISIBLE_RAY_HITS:
                break

        if direct_hits >= MIN_VISIBLE_RAY_HITS:
            visible_count += 1

    jar_obj.hide_viewport = False
    backdrop_obj.hide_viewport = False
    depsgraph.update()

    visible_fraction = visible_count / len(retained_beans)
    if visible_fraction >= 0.70:
        regime = "low"
    elif visible_fraction >= 0.45:
        regime = "medium"
    else:
        regime = "high"
    return visible_count, visible_fraction, regime


def _strip_png_metadata_and_hash(raw_png_path: Path, final_png_path: Path) -> str:
    """Re-save 8-bit RGB PNG with zero text/EXIF chunks and return SHA-256 hex digest."""
    final_png_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(raw_png_path) as img:
        rgb_img = img.convert("RGB")
        empty_info = PngImagePlugin.PngInfo()
        rgb_img.save(final_png_path, format="PNG", pnginfo=empty_info, compress_level=6)

    with Image.open(final_png_path) as verified:
        if verified.size != (IMAGE_WIDTH, IMAGE_HEIGHT) or verified.mode != "RGB":
            raise RuntimeError(f"Unexpected PNG dimensions/mode: {verified.size} {verified.mode}")
        if verified.text:
            raise RuntimeError(f"Unexpected PNG text metadata chunks: {verified.text}")
        if any(k.lower() in ("exif", "software", "date", "comment") for k in verified.info):
            raise RuntimeError(f"Unexpected PNG info metadata keys: {verified.info}")

    return hashlib.sha256(final_png_path.read_bytes()).hexdigest()


def render_scene(
    scene_cfg: SceneConfig,
    output_dir: Path,
    samples: int = DEFAULT_CYCLES_SAMPLES,
) -> dict[str, object]:
    """Simulate, gate, raycast, render, and return the private manifest record for one jar."""
    t_start = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    backend = configure_cycles_render(scene, samples=samples)

    rng = np.random.default_rng(scene_cfg.seed)
    backdrop_obj = _build_studio_backdrop_and_lights(scene, scene_cfg.jar_spec)

    jar_obj = build_jar_mesh(scene_cfg.jar_spec, name="JarGlass")
    jar_obj.data.materials.append(create_glass_material())

    beans, settle_frame = _simulate_and_settle_beans(scene, scene_cfg, rng)
    retained_beans, removed_count = _apply_strict_containment_gate(beans, scene_cfg.jar_spec)
    true_count = len(retained_beans)
    if true_count < 1:
        raise RuntimeError(
            f"Scene {scene_cfg.scene_id} retained 0 beans inside cavity (spawned={len(beans)}, removed={removed_count})"
        )

    lid_obj = build_lid_mesh(scene_cfg.jar_spec, name="JarLid")
    lid_obj.data.materials.append(create_lid_material(scene_cfg.jar_spec.lid_type))

    cam_obj = _setup_autoframed_camera(scene, jar_obj, lid_obj)
    visible_count, visible_fraction, occlusion_regime = _compute_raycast_visibility(
        scene=scene,
        cam_obj=cam_obj,
        retained_beans=retained_beans,
        jar_obj=jar_obj,
        backdrop_obj=backdrop_obj,
    )

    rel_image_path = f"images/{scene_cfg.image_filename}"
    final_png_path = output_dir / rel_image_path

    with tempfile.TemporaryDirectory(prefix="temp_alloc_render_") as tmp_dir:
        raw_png_path = Path(tmp_dir) / "raw.png"
        scene.render.filepath = str(raw_png_path)
        bpy.ops.render.render(write_still=True)
        image_sha256 = _strip_png_metadata_and_hash(raw_png_path, final_png_path)

    elapsed = time.perf_counter() - t_start
    return {
        "scene_id": scene_cfg.scene_id,
        "split": scene_cfg.split,
        "image_path": rel_image_path,
        "image_sha256": image_sha256,
        "width": IMAGE_WIDTH,
        "height": IMAGE_HEIGHT,
        "true_count": true_count,
        "target_count": scene_cfg.target_count,
        "spawned_count": scene_cfg.target_count,
        "removed_count": removed_count,
        "visible_count": visible_count,
        "visible_fraction": round(visible_fraction, 6),
        "occlusion_regime": occlusion_regime,
        "target_occlusion": scene_cfg.target_occlusion,
        "count_stratum": scene_cfg.count_stratum,
        "jar_shape": scene_cfg.jar_spec.shape,
        "style_group": scene_cfg.style_group,
        "seed": scene_cfg.seed,
        "bean_scale": round(scene_cfg.bean_scale, 6),
        "fill_ratio": round(scene_cfg.fill_ratio, 6),
        "opacity": round(scene_cfg.opacity, 6),
        "jar_spec": asdict(scene_cfg.jar_spec),
        "render_backend": backend,
        "samples": samples,
        "settle_frame": settle_frame,
        "render_seconds": round(elapsed, 3),
    }


def to_public_record(private_record: dict[str, object]) -> dict[str, object]:
    """Project a private manifest record down to non-leaking public inference fields."""
    return {
        "scene_id": private_record["scene_id"],
        "split": private_record["split"],
        "image_path": private_record["image_path"],
        "image_sha256": private_record["image_sha256"],
        "width": private_record["width"],
        "height": private_record["height"],
    }


def _load_existing_records(jsonl_path: Path) -> dict[str, dict[str, object]]:
    """Read existing JSONL records keyed by scene_id."""
    if not jsonl_path.exists():
        return {}
    records: dict[str, dict[str, object]] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records[str(rec["scene_id"])] = rec
    return records


def _write_ordered_manifests(
    output_dir: Path,
    canonical_order: list[str],
    private_records: dict[str, dict[str, object]],
) -> None:
    """Persist public and private JSONL manifests in deterministic canonical order."""
    order_index = {sid: idx for idx, sid in enumerate(canonical_order)}
    ordered_ids = sorted(private_records.keys(), key=lambda sid: order_index.get(sid, sys.maxsize))

    private_path = output_dir / "private_scene_manifest.jsonl"
    public_path = output_dir / "public_inference_index.jsonl"
    tmp_priv = output_dir / ".private_scene_manifest.jsonl.tmp"
    tmp_pub = output_dir / ".public_inference_index.jsonl.tmp"

    priv_lines = [json.dumps(private_records[sid], sort_keys=True) for sid in ordered_ids]
    pub_lines = [json.dumps(to_public_record(private_records[sid]), sort_keys=True) for sid in ordered_ids]

    tmp_priv.write_text("\n".join(priv_lines) + ("\n" if priv_lines else ""), encoding="utf-8")
    tmp_pub.write_text("\n".join(pub_lines) + ("\n" if pub_lines else ""), encoding="utf-8")
    tmp_priv.replace(private_path)
    tmp_pub.replace(public_path)


def render_benchmark(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    splits: list[str] | tuple[str, ...] | None = None,
    limit: int | None = None,
    resume: bool = False,
    samples: int = DEFAULT_CYCLES_SAMPLES,
    master_seed: int = 20261209,
    scene_id: str | None = None,
) -> list[dict[str, object]]:
    """Render selected benchmark scenes and update public/private JSONL manifests."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_configs = build_scene_configs(splits=None, master_seed=master_seed)
    canonical_order = [cfg.scene_id for cfg in all_configs]

    selected = build_scene_configs(splits=splits, master_seed=master_seed)
    if scene_id is not None:
        selected = [cfg for cfg in selected if cfg.scene_id == scene_id]
        if not selected:
            raise ValueError(f"Scene {scene_id!r} not found in selected splits")

    existing_records = _load_existing_records(output_dir / "private_scene_manifest.jsonl")
    selected_ids = {cfg.scene_id for cfg in selected}
    if resume:
        private_records = dict(existing_records)
    elif splits is not None:
        private_records = {sid: rec for sid, rec in existing_records.items() if sid not in selected_ids}
    else:
        private_records = {}
    rendered_now: list[dict[str, object]] = []
    todo: list[SceneConfig] = []

    for cfg in selected:
        if resume and cfg.scene_id in private_records:
            existing = private_records[cfg.scene_id]
            img_file = output_dir / str(existing["image_path"])
            if img_file.exists():
                digest = hashlib.sha256(img_file.read_bytes()).hexdigest()
                if digest == existing["image_sha256"]:
                    continue
        todo.append(cfg)

    if limit is not None:
        todo = todo[:limit]

    total = len(todo)
    logger.info("Rendering %d scene(s) into %s (samples=%d)", total, output_dir, samples)
    for idx, cfg in enumerate(todo, start=1):
        rec = render_scene(cfg, output_dir=output_dir, samples=samples)
        private_records[cfg.scene_id] = rec
        rendered_now.append(rec)
        _write_ordered_manifests(output_dir, canonical_order, private_records)
        logger.info(
            "[%d/%d] %s (%s, %s): true=%d/%d vis=%d (%.2f, %s) %.2fs [%s]",
            idx,
            total,
            rec["scene_id"],
            rec["jar_shape"],
            rec["split"],
            rec["true_count"],
            rec["spawned_count"],
            rec["visible_count"],
            rec["visible_fraction"],
            rec["occlusion_regime"],
            rec["render_seconds"],
            rec["render_backend"],
        )

    if not todo:
        _write_ordered_manifests(output_dir, canonical_order, private_records)

    return rendered_now


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for headless benchmark rendering."""
    parser = argparse.ArgumentParser(description="Render seeded 3D jelly-bean jar benchmark scenes.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--splits", nargs="+", choices=tuple(SPLIT_SIZES.keys()), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--samples", type=int, default=DEFAULT_CYCLES_SAMPLES)
    parser.add_argument("--master-seed", type=int, default=20261209)
    parser.add_argument("--scene-id", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for rendering benchmark scenes."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parse_args(argv)
    render_benchmark(
        output_dir=args.output_dir,
        splits=args.splits,
        limit=args.limit,
        resume=args.resume,
        samples=args.samples,
        master_seed=args.master_seed,
        scene_id=args.scene_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
