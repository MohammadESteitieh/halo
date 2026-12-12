"""Jar cavity SDFs, glass jar and lid meshes, and 3D jelly bean templates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import bmesh
    import bpy
else:
    try:
        import bmesh
        import bpy
    except ImportError:
        bmesh = None  # type: ignore[assignment]
        bpy = None  # type: ignore[assignment]

ID_JAR_SHAPES: tuple[str, ...] = ("cylinder_mason", "wide_apothecary", "tall_olive")
OOD_JAR_SHAPES: tuple[str, ...] = ("hexagonal_prism", "tapered_bulb", "square_biscuit")
ALL_JAR_SHAPES: tuple[str, ...] = (*ID_JAR_SHAPES, *OOD_JAR_SHAPES)
STYLE_GROUPS: tuple[str, ...] = ("id_vibrant", "ood_exotic")

_REVOLUTION_SHAPES: frozenset[str] = frozenset({"cylinder_mason", "wide_apothecary", "tall_olive", "tapered_bulb"})
_PROFILE_SEGMENTS = 48
_REVOLUTION_THETA_SEGMENTS = 64
_ROUND_CORNER_SEGMENTS = 10

_ID_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.76, 0.02, 0.03),
    (0.92, 0.22, 0.01),
    (0.92, 0.68, 0.02),
    (0.06, 0.56, 0.06),
    (0.03, 0.18, 0.76),
    (0.38, 0.04, 0.66),
    (0.82, 0.06, 0.38),
    (0.90, 0.86, 0.74),
)

_OOD_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.16, 0.08, 0.06),
    (0.11, 0.05, 0.19),
    (0.05, 0.24, 0.27),
    (0.55, 0.38, 0.07),
    (0.06, 0.23, 0.12),
    (0.38, 0.04, 0.10),
    (0.24, 0.26, 0.31),
    (0.56, 0.20, 0.34),
)

_OOD_ACCENT_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.88, 0.76, 0.52),
    (0.75, 0.86, 0.90),
    (0.90, 0.54, 0.32),
    (0.72, 0.64, 0.88),
)


@dataclass(frozen=True)
class JarSpec:
    """Geometric specification for a glass jar cavity and lid."""

    shape: str
    inner_radius: float
    inner_height: float
    z_floor: float = 0.006
    wall_thickness: float = 0.0035
    neck_ratio: float = 0.82
    corner_radius_ratio: float = 0.24
    rim_margin: float = 0.006
    wall_clearance: float = 0.0003
    lid_type: str = "metal"
    lid_height: float = 0.016

    def __post_init__(self) -> None:
        if self.shape not in ALL_JAR_SHAPES:
            raise ValueError(f"Unknown jar shape {self.shape!r}; expected one of {ALL_JAR_SHAPES}")
        if self.inner_radius <= 0.0 or self.inner_height <= 0.0:
            raise ValueError("inner_radius and inner_height must be positive")
        if self.lid_type not in ("metal", "cork"):
            raise ValueError(f"Unknown lid_type {self.lid_type!r}")

    @property
    def z_rim(self) -> float:
        """Top height of the inner containment cavity."""
        return self.z_floor + self.inner_height

    @property
    def mouth_radius(self) -> float:
        """Inner mouth radius (or half-width) at z_rim."""
        if self.shape in _REVOLUTION_SHAPES:
            return self.inner_radius * self.neck_ratio
        return self.inner_radius


def cavity_bounds(jar_spec: JarSpec) -> tuple[float, float]:
    """Return analytical [z_floor, z_rim] bounds for the jar cavity."""
    return (jar_spec.z_floor, jar_spec.z_rim)


def _revolution_profile(jar_spec: JarSpec) -> tuple[np.ndarray, np.ndarray]:
    """Sample inner radial profile (r_vals, z_vals) from z_floor to z_rim."""
    u = np.linspace(0.0, 1.0, _PROFILE_SEGMENTS + 1)
    z_vals = jar_spec.z_floor + u * jar_spec.inner_height
    r_body = jar_spec.inner_radius
    r_neck = jar_spec.neck_ratio * r_body

    if jar_spec.shape == "cylinder_mason":
        t = np.clip((u - 0.72) / 0.16, 0.0, 1.0)
        blend = 0.5 * (1.0 - np.cos(np.pi * t))
        r_vals = r_body - (r_body - r_neck) * blend
    elif jar_spec.shape == "wide_apothecary":
        barrel = r_body * (0.92 + 0.08 * np.sin(np.pi * np.clip(u / 0.84, 0.0, 1.0)))
        t = np.clip((u - 0.78) / 0.12, 0.0, 1.0)
        blend = 0.5 * (1.0 - np.cos(np.pi * t))
        r_vals = barrel * (1.0 - blend) + r_neck * blend
    elif jar_spec.shape == "tall_olive":
        t = np.clip((u - 0.82) / 0.11, 0.0, 1.0)
        blend = 0.5 * (1.0 - np.cos(np.pi * t))
        r_vals = r_body - (r_body - r_neck) * blend
    elif jar_spec.shape == "tapered_bulb":
        r_base = 0.72 * r_body
        t_swell = np.clip(u / 0.32, 0.0, 1.0)
        swell = r_base + (r_body - r_base) * 0.5 * (1.0 - np.cos(np.pi * t_swell))
        t_taper = np.clip((u - 0.32) / 0.54, 0.0, 1.0)
        taper = r_body - (r_body - r_neck) * 0.5 * (1.0 - np.cos(np.pi * t_taper))
        r_vals = np.where(u <= 0.32, swell, taper)
    else:
        raise ValueError(f"Shape {jar_spec.shape!r} does not have a revolution profile")

    return r_vals, z_vals


def _revolution_sdf(pts: np.ndarray, jar_spec: JarSpec) -> np.ndarray:
    """Exact 3D Euclidean SDF for axisymmetric profiles defined over [z_floor, z_rim]."""
    r_vals, z_vals = _revolution_profile(jar_spec)
    r_q = np.hypot(pts[:, 0], pts[:, 1])
    z_q = pts[:, 2]

    seg_a_r = np.concatenate([[0.0], r_vals[:-1], [r_vals[-1]]])
    seg_a_z = np.concatenate([[jar_spec.z_floor], z_vals[:-1], [jar_spec.z_rim]])
    seg_b_r = np.concatenate([[r_vals[0]], r_vals[1:], [0.0]])
    seg_b_z = np.concatenate([[jar_spec.z_floor], z_vals[1:], [jar_spec.z_rim]])

    seg_a = np.stack([seg_a_r, seg_a_z], axis=-1)[None, :, :]
    seg_b = np.stack([seg_b_r, seg_b_z], axis=-1)[None, :, :]
    p = np.stack([r_q, z_q], axis=-1)[:, None, :]

    ab = seg_b - seg_a
    ab_len_sq = np.maximum(np.sum(ab * ab, axis=-1), 1e-18)
    ap = p - seg_a
    t = np.clip(np.sum(ap * ab, axis=-1) / ab_len_sq, 0.0, 1.0)
    closest = seg_a + t[..., None] * ab
    min_dist = np.min(np.linalg.norm(p - closest, axis=-1), axis=-1)

    r_limit = np.interp(z_q, z_vals, r_vals)
    inside = (z_q >= jar_spec.z_floor) & (z_q <= jar_spec.z_rim) & (r_q <= r_limit)
    return np.where(inside, -min_dist, min_dist)


def _sd_hexagon_2d(x: np.ndarray, y: np.ndarray, inradius: float) -> np.ndarray:
    """Exact 2D signed distance to a regular hexagon of apothem `inradius`."""
    kx = -math.sqrt(3.0) * 0.5
    ky = 0.5
    kz = 1.0 / math.sqrt(3.0)
    px = np.abs(x)
    py = np.abs(y)
    dot = kx * px + ky * py
    reflect = dot < 0.0
    px = np.where(reflect, px - 2.0 * dot * kx, px)
    py = np.where(reflect, py - 2.0 * dot * ky, py)
    px = px - np.clip(px, -kz * inradius, kz * inradius)
    py = py - inradius
    sign = np.where(py >= 0.0, 1.0, -1.0)
    return np.hypot(px, py) * sign


def _sd_rounded_box_2d(x: np.ndarray, y: np.ndarray, half_w: float, corner_r: float) -> np.ndarray:
    """Exact 2D signed distance to an axis-aligned rounded square."""
    inner = half_w - corner_r
    qx = np.abs(x) - inner
    qy = np.abs(y) - inner
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - corner_r


def _extrude_sdf(d_xy: np.ndarray, z: np.ndarray, z_floor: float, z_rim: float) -> np.ndarray:
    """Combine a 2D cross-section SDF with exact [z_floor, z_rim] bounds."""
    d_z = np.maximum(z_floor - z, z - z_rim)
    outside = np.hypot(np.maximum(d_xy, 0.0), np.maximum(d_z, 0.0))
    inside = np.minimum(np.maximum(d_xy, d_z), 0.0)
    return outside + inside


def cavity_sdf(points_xyz: np.ndarray, jar_spec: JarSpec) -> np.ndarray:
    """Evaluate analytical inner-cavity SDF (<= 0 inside, > 0 outside) in world space."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    squeeze = pts.ndim == 1
    if squeeze:
        pts = pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points shape (N, 3) or (3,), got {pts.shape}")

    if jar_spec.shape in _REVOLUTION_SHAPES:
        result = _revolution_sdf(pts, jar_spec)
    elif jar_spec.shape == "hexagonal_prism":
        d_xy = _sd_hexagon_2d(pts[:, 0], pts[:, 1], jar_spec.inner_radius)
        result = _extrude_sdf(d_xy, pts[:, 2], jar_spec.z_floor, jar_spec.z_rim)
    elif jar_spec.shape == "square_biscuit":
        corner_r = jar_spec.inner_radius * jar_spec.corner_radius_ratio
        d_xy = _sd_rounded_box_2d(pts[:, 0], pts[:, 1], jar_spec.inner_radius, corner_r)
        result = _extrude_sdf(d_xy, pts[:, 2], jar_spec.z_floor, jar_spec.z_rim)
    else:
        raise ValueError(f"Unsupported jar shape: {jar_spec.shape!r}")

    return result[0] if squeeze else result


def _unit_perimeter_points(jar_spec: JarSpec) -> list[tuple[float, float]]:
    """Return ordered 2D unit-scale (radius=1) perimeter coordinates around Z."""
    if jar_spec.shape in _REVOLUTION_SHAPES:
        angles = np.linspace(0.0, 2.0 * math.pi, _REVOLUTION_THETA_SEGMENTS, endpoint=False)
        return [(math.cos(float(a)), math.sin(float(a))) for a in angles]
    if jar_spec.shape == "hexagonal_prism":
        circum = 1.0 / math.cos(math.pi / 6.0)
        angles = [k * (math.pi / 3.0) for k in range(6)]
        return [(circum * math.cos(a), circum * math.sin(a)) for a in angles]
    if jar_spec.shape == "square_biscuit":
        c = jar_spec.corner_radius_ratio
        inner = 1.0 - c
        centers = [
            (inner, inner, 0.0),
            (-inner, inner, math.pi * 0.5),
            (-inner, -inner, math.pi),
            (inner, -inner, math.pi * 1.5),
        ]
        pts: list[tuple[float, float]] = []
        for cx, cy, start_a in centers:
            for step in range(_ROUND_CORNER_SEGMENTS + 1):
                ang = start_a + (step / _ROUND_CORNER_SEGMENTS) * (math.pi * 0.5)
                pts.append((cx + c * math.cos(ang), cy + c * math.sin(ang)))
        return pts
    raise ValueError(f"Unsupported jar shape: {jar_spec.shape!r}")


def _scaled_ring_vertices(
    jar_spec: JarSpec,
    scale_r: float,
    offset_wall: float = 0.0,
) -> list[tuple[float, float]]:
    """Compute 2D cross-section ring at scale_r with exact normal offset for polygons/rounded box."""
    if jar_spec.shape in _REVOLUTION_SHAPES:
        r = scale_r + offset_wall
        return [(r * ux, r * uy) for ux, uy in _unit_perimeter_points(jar_spec)]
    if jar_spec.shape == "hexagonal_prism":
        inradius = scale_r + offset_wall
        circum = inradius / math.cos(math.pi / 6.0)
        angles = [k * (math.pi / 3.0) for k in range(6)]
        return [(circum * math.cos(a), circum * math.sin(a)) for a in angles]
    if jar_spec.shape == "square_biscuit":
        half_w = scale_r + offset_wall
        corner_r = scale_r * jar_spec.corner_radius_ratio + offset_wall
        inner = half_w - corner_r
        centers = [
            (inner, inner, 0.0),
            (-inner, inner, math.pi * 0.5),
            (-inner, -inner, math.pi),
            (inner, -inner, math.pi * 1.5),
        ]
        pts: list[tuple[float, float]] = []
        for cx, cy, start_a in centers:
            for step in range(_ROUND_CORNER_SEGMENTS + 1):
                ang = start_a + (step / _ROUND_CORNER_SEGMENTS) * (math.pi * 0.5)
                pts.append((cx + corner_r * math.cos(ang), cy + corner_r * math.sin(ang)))
        return pts
    raise ValueError(f"Unsupported jar shape: {jar_spec.shape!r}")


def _add_closed_lathe_mesh(
    name: str,
    rings: list[tuple[list[tuple[float, float]], float]],
    smooth: bool,
) -> bpy.types.Object:
    """Build a closed manifold mesh from concentric XY rings at increasing/looping Z."""
    bm = bmesh.new()
    n_seg = len(rings[0][0])

    first_z = rings[0][1]
    last_z = rings[-1][1]
    v_start = bm.verts.new((0.0, 0.0, first_z))
    ring_verts: list[list[bmesh.types.BMVert]] = []
    for xy_pts, z_val in rings:
        ring_verts.append([bm.verts.new((x, y, z_val)) for x, y in xy_pts])
    v_end = bm.verts.new((0.0, 0.0, last_z))

    for i in range(n_seg):
        j = (i + 1) % n_seg
        bm.faces.new((v_start, ring_verts[0][j], ring_verts[0][i]))

    for r_idx in range(len(ring_verts) - 1):
        cur_r = ring_verts[r_idx]
        nxt_r = ring_verts[r_idx + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            bm.faces.new((cur_r[i], cur_r[j], nxt_r[j], nxt_r[i]))

    last_ring = ring_verts[-1]
    for i in range(n_seg):
        j = (i + 1) % n_seg
        bm.faces.new((last_ring[i], last_ring[j], v_end))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for face in bm.faces:
        face.smooth = smooth

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _add_hollow_tube_mesh(
    name: str,
    rings: list[tuple[list[tuple[float, float]], float]],
) -> bpy.types.Object:
    """Build a closed manifold annular tube mesh with an open central throat."""
    bm = bmesh.new()
    n_seg = len(rings[0][0])
    ring_verts: list[list[bmesh.types.BMVert]] = [
        [bm.verts.new((x, y, z_val)) for x, y in xy_pts] for xy_pts, z_val in rings
    ]
    n_rings = len(ring_verts)
    for r_idx in range(n_rings):
        cur_r = ring_verts[r_idx]
        nxt_r = ring_verts[(r_idx + 1) % n_rings]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            bm.faces.new((cur_r[i], cur_r[j], nxt_r[j], nxt_r[i]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_jar_mesh(jar_spec: JarSpec, name: str = "JarGlass") -> bpy.types.Object:
    """Build watertight glass jar mesh whose inner cavity matches `cavity_sdf`."""
    w = jar_spec.wall_thickness
    lip_h = 0.008
    rings: list[tuple[list[tuple[float, float]], float]] = []

    if jar_spec.shape in _REVOLUTION_SHAPES:
        r_vals, z_vals = _revolution_profile(jar_spec)
        for r_val, z_val in zip(r_vals, z_vals, strict=True):
            rings.append((_scaled_ring_vertices(jar_spec, float(r_val), 0.0), float(z_val)))
        r_mouth = float(r_vals[-1])
        rings.append((_scaled_ring_vertices(jar_spec, r_mouth, 0.0), jar_spec.z_rim + lip_h * 0.7))
        rings.append((_scaled_ring_vertices(jar_spec, r_mouth, w * 0.65), jar_spec.z_rim + lip_h))
        rings.append((_scaled_ring_vertices(jar_spec, r_mouth, w * 1.45), jar_spec.z_rim + lip_h * 0.6))
        rings.append((_scaled_ring_vertices(jar_spec, r_mouth, w * 1.35), jar_spec.z_rim + 0.0005))
        for r_val, z_val in zip(reversed(r_vals), reversed(z_vals), strict=True):
            rings.append((_scaled_ring_vertices(jar_spec, float(r_val), w), float(z_val)))
        rings.append((_scaled_ring_vertices(jar_spec, float(r_vals[0]), w * 0.8), 0.0015))
        rings.append((_scaled_ring_vertices(jar_spec, float(r_vals[0]), w * 0.4), 0.0))
        smooth = True
    else:
        n_vert = 8
        z_inner = np.linspace(jar_spec.z_floor, jar_spec.z_rim, n_vert)
        r_in = jar_spec.inner_radius
        for z_val in z_inner:
            rings.append((_scaled_ring_vertices(jar_spec, r_in, 0.0), float(z_val)))
        rings.append((_scaled_ring_vertices(jar_spec, r_in, 0.0), jar_spec.z_rim + lip_h * 0.7))
        rings.append((_scaled_ring_vertices(jar_spec, r_in, w * 0.65), jar_spec.z_rim + lip_h))
        rings.append((_scaled_ring_vertices(jar_spec, r_in, w * 1.45), jar_spec.z_rim + lip_h * 0.6))
        rings.append((_scaled_ring_vertices(jar_spec, r_in, w * 1.35), jar_spec.z_rim + 0.0005))
        for z_val in reversed(z_inner):
            rings.append((_scaled_ring_vertices(jar_spec, r_in, w), float(z_val)))
        rings.append((_scaled_ring_vertices(jar_spec, r_in, w * 0.8), 0.0015))
        rings.append((_scaled_ring_vertices(jar_spec, r_in, w * 0.4), 0.0))
        smooth = jar_spec.shape != "hexagonal_prism"

    return _add_closed_lathe_mesh(name=name, rings=rings, smooth=smooth)


def build_jar_physics_proxy(jar_spec: JarSpec, name: str = "JarPhysicsProxy") -> bpy.types.Object:
    """Build a lightweight closed jar collider whose inner cavity matches `cavity_sdf`."""
    w = jar_spec.wall_thickness
    lip_h = 0.008
    rings: list[tuple[list[tuple[float, float]], float]] = []

    if jar_spec.shape in _REVOLUTION_SHAPES:
        r_vals, z_vals = _revolution_profile(jar_spec)
        sample_idx = np.unique(np.linspace(0, len(r_vals) - 1, 13, dtype=int))
        r_sub = r_vals[sample_idx]
        z_sub = z_vals[sample_idx]
        angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        unit_pts = [(math.cos(float(a)), math.sin(float(a))) for a in angles]
        for r_val, z_val in zip(r_sub, z_sub, strict=True):
            r_f = float(r_val)
            rings.append(([(r_f * ux, r_f * uy) for ux, uy in unit_pts], float(z_val)))
        r_mouth = float(r_sub[-1])
        rings.append(([(r_mouth * ux, r_mouth * uy) for ux, uy in unit_pts], jar_spec.z_rim + lip_h))
        rings.append(([((r_mouth + w) * ux, (r_mouth + w) * uy) for ux, uy in unit_pts], jar_spec.z_rim + lip_h))
        for r_val, z_val in zip(reversed(r_sub), reversed(z_sub), strict=True):
            r_o = float(r_val) + w
            rings.append(([(r_o * ux, r_o * uy) for ux, uy in unit_pts], float(z_val)))
        rings.append(
            ([((float(r_sub[0]) + w * 0.5) * ux, (float(r_sub[0]) + w * 0.5) * uy) for ux, uy in unit_pts], 0.0)
        )
        return _add_closed_lathe_mesh(name=name, rings=rings, smooth=False)

    r_in = jar_spec.inner_radius
    z_bot = jar_spec.z_floor
    z_top = jar_spec.z_rim
    for z_val in (z_bot, 0.5 * (z_bot + z_top), z_top):
        rings.append((_scaled_ring_vertices(jar_spec, r_in, 0.0), float(z_val)))
    rings.append((_scaled_ring_vertices(jar_spec, r_in, 0.0), z_top + lip_h))
    rings.append((_scaled_ring_vertices(jar_spec, r_in, w), z_top + lip_h))
    for z_val in (z_top, 0.5 * (z_bot + z_top), z_bot):
        rings.append((_scaled_ring_vertices(jar_spec, r_in, w), float(z_val)))
    rings.append((_scaled_ring_vertices(jar_spec, r_in, w * 0.5), 0.0))
    return _add_closed_lathe_mesh(name=name, rings=rings, smooth=False)


def build_lid_mesh(jar_spec: JarSpec, name: str = "JarLid") -> bpy.types.Object:
    """Build a metal or cork lid seated strictly above `z_rim` so beans stay unobstructed."""
    w = jar_spec.wall_thickness
    r_mouth = jar_spec.mouth_radius
    z_base = jar_spec.z_rim + 0.0005
    z_top = jar_spec.z_rim + jar_spec.lid_height
    lip_h = 0.008

    if jar_spec.lid_type == "cork":
        r_bot = max(r_mouth * 0.96, r_mouth - 0.0008)
        r_top = r_mouth + w * 1.55
        rings = [
            (_scaled_ring_vertices(jar_spec, r_bot, 0.0), z_base),
            (_scaled_ring_vertices(jar_spec, r_mouth + w * 1.2, 0.0), jar_spec.z_rim + lip_h * 0.9),
            (_scaled_ring_vertices(jar_spec, r_top, 0.0), z_top - 0.002),
            (_scaled_ring_vertices(jar_spec, r_top * 0.96, 0.0), z_top),
        ]
        smooth = jar_spec.shape != "hexagonal_prism"
        return _add_closed_lathe_mesh(name=name, rings=rings, smooth=smooth)

    outer_offset = w * 1.65
    skirt_z = jar_spec.z_rim + 0.001
    top_inner_z = jar_spec.z_rim + lip_h + 0.001
    rings = [
        (_scaled_ring_vertices(jar_spec, r_mouth, w * 1.48), top_inner_z),
        (_scaled_ring_vertices(jar_spec, r_mouth, w * 1.48), skirt_z),
        (_scaled_ring_vertices(jar_spec, r_mouth, outer_offset), skirt_z),
        (_scaled_ring_vertices(jar_spec, r_mouth, outer_offset), z_top - 0.002),
        (_scaled_ring_vertices(jar_spec, r_mouth, outer_offset - 0.0015), z_top),
    ]
    smooth = jar_spec.shape != "hexagonal_prism"
    return _add_closed_lathe_mesh(name=name, rings=rings, smooth=smooth)


def build_funnel_mesh(
    jar_spec: JarSpec,
    name: str = "DropFunnel",
    funnel_height: float | None = None,
) -> bpy.types.Object:
    """Build an open-throat hollow rigid-body collider funnel placed above `z_rim`."""
    r_bot = jar_spec.mouth_radius * 0.90
    r_top = max(jar_spec.inner_radius * 1.55, r_bot * 1.9)
    z_bot = jar_spec.z_rim + 0.001
    h_val = funnel_height if funnel_height is not None else max(0.24, jar_spec.inner_height * 1.4)
    z_top = z_bot + h_val
    wall = 0.003

    if jar_spec.shape in _REVOLUTION_SHAPES:
        angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        unit_pts = [(math.cos(float(a)), math.sin(float(a))) for a in angles]
        rings = [
            ([(r_bot * ux, r_bot * uy) for ux, uy in unit_pts], z_bot),
            ([(r_top * ux, r_top * uy) for ux, uy in unit_pts], z_top),
            ([((r_top + wall) * ux, (r_top + wall) * uy) for ux, uy in unit_pts], z_top),
            ([((r_bot + wall) * ux, (r_bot + wall) * uy) for ux, uy in unit_pts], z_bot),
        ]
    else:
        rings = [
            (_scaled_ring_vertices(jar_spec, r_bot, 0.0), z_bot),
            (_scaled_ring_vertices(jar_spec, r_top, 0.0), z_top),
            (_scaled_ring_vertices(jar_spec, r_top, wall), z_top),
            (_scaled_ring_vertices(jar_spec, r_bot, wall), z_bot),
        ]
    return _add_hollow_tube_mesh(name=name, rings=rings)


def build_bean_template_mesh(
    name: str,
    rx: float,
    ry: float,
    rz: float,
    bend: float = 0.24,
    u_segments: int = 12,
    v_segments: int = 7,
) -> bpy.types.Mesh:
    """Create a smooth 3D kidney-shaped jelly bean mesh template."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u_segments, v_segments=v_segments, radius=1.0)
    for vert in bm.verts:
        x_u, y_u, z_u = vert.co.x, vert.co.y, vert.co.z
        kidney_shift = -bend * (1.0 - x_u * x_u) + 0.08 * bend * (x_u * x_u - 0.5)
        vert.co.x = x_u * rx
        vert.co.y = (y_u + kidney_shift) * ry
        vert.co.z = z_u * rz

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for face in bm.faces:
        face.smooth = True

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def create_glass_material(name: str = "JarGlassMat") -> bpy.types.Material:
    """Create clear borosilicate glass material (IOR=1.52) passing shadow rays cleanly."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    bsdf = nodes.get("Principled BSDF")
    output = nodes.get("Material Output")
    bsdf.inputs["Base Color"].default_value = (0.97, 0.99, 0.995, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.02
    bsdf.inputs["IOR"].default_value = 1.52
    bsdf.inputs["Transmission Weight"].default_value = 0.98
    bsdf.inputs["Specular IOR Level"].default_value = 0.55
    bsdf.inputs["Coat Weight"].default_value = 0.15
    bsdf.inputs["Coat Roughness"].default_value = 0.02

    light_path = nodes.new("ShaderNodeLightPath")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    transparent.inputs["Color"].default_value = (0.95, 0.97, 0.97, 1.0)
    mix_shader = nodes.new("ShaderNodeMixShader")

    links.new(light_path.outputs["Is Shadow Ray"], mix_shader.inputs["Fac"])
    links.new(bsdf.outputs["BSDF"], mix_shader.inputs[1])
    links.new(transparent.outputs["BSDF"], mix_shader.inputs[2])
    links.new(mix_shader.outputs["Shader"], output.inputs["Surface"])
    return mat


def create_lid_material(lid_type: str, name: str = "JarLidMat") -> bpy.types.Material:
    """Create brushed metal or natural cork lid material."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    if lid_type == "metal":
        bsdf.inputs["Base Color"].default_value = (0.76, 0.77, 0.79, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.92
        bsdf.inputs["Roughness"].default_value = 0.24
        bsdf.inputs["Anisotropic"].default_value = 0.35
        return mat

    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 48.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.48, 0.33, 0.19, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.74, 0.57, 0.38, 1.0)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.002
    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.86
    return mat


def create_bean_palette_materials(
    style_group: str,
    opacity: float,
    rng: np.random.Generator,
) -> list[bpy.types.Material]:
    """Build a set of vibrant ID or pearlescent/striped OOD jelly bean materials."""
    if style_group not in STYLE_GROUPS:
        raise ValueError(f"Unknown style_group {style_group!r}")

    materials: list[bpy.types.Material] = []
    trans_weight = float(np.clip(0.14 * (1.0 - opacity), 0.0, 0.06))
    subsurf_weight = float(np.clip(0.24 - 0.14 * opacity, 0.06, 0.22))

    if style_group == "id_vibrant":
        for idx, rgb in enumerate(_ID_PALETTE):
            mat = bpy.data.materials.new(name=f"BeanID_{idx}")
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
            bsdf.inputs["Roughness"].default_value = float(rng.uniform(0.08, 0.16))
            bsdf.inputs["IOR"].default_value = 1.46
            bsdf.inputs["Transmission Weight"].default_value = trans_weight
            bsdf.inputs["Subsurface Weight"].default_value = subsurf_weight
            bsdf.inputs["Subsurface Radius"].default_value = (0.004, 0.0025, 0.002)
            bsdf.inputs["Subsurface Scale"].default_value = 0.003
            bsdf.inputs["Coat Weight"].default_value = 0.50
            bsdf.inputs["Coat Roughness"].default_value = 0.06
            materials.append(mat)
        return materials

    for idx, rgb in enumerate(_OOD_PALETTE):
        mat = bpy.data.materials.new(name=f"BeanOOD_{idx}")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = nodes.get("Principled BSDF")

        if idx % 2 == 0:
            accent = _OOD_ACCENT_PALETTE[idx % len(_OOD_ACCENT_PALETTE)]
            tex_coord = nodes.new("ShaderNodeTexCoord")
            wave = nodes.new("ShaderNodeTexWave")
            wave.wave_type = "BANDS"
            wave.bands_direction = "X"
            wave.inputs["Scale"].default_value = 18.0
            wave.inputs["Distortion"].default_value = 2.5
            ramp = nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.42
            ramp.color_ramp.elements[0].color = (*rgb, 1.0)
            ramp.color_ramp.elements[1].position = 0.62
            ramp.color_ramp.elements[1].color = (*accent, 1.0)
            links.new(tex_coord.outputs["Object"], wave.inputs["Vector"])
            links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
            links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)

        bsdf.inputs["Metallic"].default_value = 0.14
        bsdf.inputs["Roughness"].default_value = float(rng.uniform(0.14, 0.24))
        bsdf.inputs["IOR"].default_value = 1.49
        bsdf.inputs["Transmission Weight"].default_value = trans_weight * 0.5
        bsdf.inputs["Subsurface Weight"].default_value = subsurf_weight * 0.5
        bsdf.inputs["Coat Weight"].default_value = 0.55
        bsdf.inputs["Coat Roughness"].default_value = 0.10
        bsdf.inputs["Thin Film Thickness"].default_value = float(rng.uniform(360.0, 580.0))
        bsdf.inputs["Thin Film IOR"].default_value = 1.44
        materials.append(mat)

    return materials
