"""Multi-view RGB, exact depth, silhouette mask, and transforms.json renderer for Track B CAD objects.

Supports two interchangeable backends for any ``TrackBCADObject`` from
``physcert3d.data.track_b_cad_generator``:

1. **Software Triangle Rasterizer** (``SoftwareTriangleRasterizer``):
   Pure-NumPy + Pillow triangle rasterizer with perspective-correct z-buffer
   depth, exact binary silhouette masks, crease-aware vertex normals, and
   deferred multi-light Phong shading with per-material optical parameters.
   Runs out-of-the-box on any CPU / Kaggle / H200 environment without Blender
   or OpenGL context dependencies.

2. **Headless Blender CLI Script Generator** (``export_blender_render_script``):
   Generates a self-contained, executable Blender Python script for photorealistic
   Cycles (CPU/GPU) or EEVEE rendering with Principled BSDF materials, 3-point
   studio lighting, exact pinhole camera intrinsics, depth/mask compositor
   outputs, and identical ``transforms.json`` schema.

Coordinate conventions
----------------------
- World frame: right-handed Z-up with object resting on ``z = 0``.
- OpenCV camera frame (``c2w_opencv``, ``w2c_opencv``): ``+X`` right, ``+Y`` down,
  ``+Z`` forward (matches ``CameraRig`` and ``physcert3d.paradigms`` runners).
- NeRF / Nerfstudio / OpenGL ``transforms.json`` frame (``transform_matrix``):
  ``+X`` right, ``+Y`` up, ``-Z`` forward, obtained via
  ``c2w_opengl = c2w_opencv @ diag(1, -1, -1, 1)``.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import math
import shutil
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from physcert3d.data.track_b_cad_generator import (
    CameraPose,
    CameraRig,
    MeshData,
    TrackBCADGenerator,
    TrackBCADObject,
)


# =============================================================================
# Physically-Inspired Optical Material Library (Matches Track B Materials)
# =============================================================================


@dataclass(frozen=True)
class MaterialAppearance:
    """Optical appearance parameters for both Phong rasterization and Blender Principled BSDF."""

    name: str
    albedo_rgb: Tuple[float, float, float]   # Linear-ish sRGB base color in [0, 1]
    ambient: float = 0.22
    diffuse: float = 0.72
    specular: float = 0.35
    shininess: float = 32.0
    metallic: float = 0.0
    roughness: float = 0.45
    ior: float = 1.45
    transmission: float = 0.0


MATERIAL_APPEARANCE: Dict[str, MaterialAppearance] = {
    "steel": MaterialAppearance(
        name="steel",
        albedo_rgb=(0.62, 0.64, 0.67),
        ambient=0.20,
        diffuse=0.58,
        specular=0.65,
        shininess=72.0,
        metallic=0.92,
        roughness=0.26,
        ior=2.50,
    ),
    "aluminum": MaterialAppearance(
        name="aluminum",
        albedo_rgb=(0.78, 0.80, 0.83),
        ambient=0.22,
        diffuse=0.62,
        specular=0.60,
        shininess=56.0,
        metallic=0.88,
        roughness=0.30,
        ior=1.44,
    ),
    "abs": MaterialAppearance(
        name="abs",
        albedo_rgb=(0.20, 0.42, 0.68),
        ambient=0.22,
        diffuse=0.78,
        specular=0.25,
        shininess=24.0,
        metallic=0.0,
        roughness=0.42,
        ior=1.54,
    ),
    "silicone": MaterialAppearance(
        name="silicone",
        albedo_rgb=(0.82, 0.36, 0.28),
        ambient=0.25,
        diffuse=0.82,
        specular=0.14,
        shininess=12.0,
        metallic=0.0,
        roughness=0.68,
        ior=1.43,
    ),
    "brass": MaterialAppearance(
        name="brass",
        albedo_rgb=(0.82, 0.65, 0.26),
        ambient=0.20,
        diffuse=0.56,
        specular=0.72,
        shininess=84.0,
        metallic=0.95,
        roughness=0.22,
        ior=1.50,
    ),
    "glass": MaterialAppearance(
        name="glass",
        albedo_rgb=(0.76, 0.87, 0.90),
        ambient=0.24,
        diffuse=0.52,
        specular=0.85,
        shininess=120.0,
        metallic=0.0,
        roughness=0.06,
        ior=1.52,
        transmission=0.85,
    ),
    "ceramic": MaterialAppearance(
        name="ceramic",
        albedo_rgb=(0.90, 0.88, 0.83),
        ambient=0.24,
        diffuse=0.76,
        specular=0.42,
        shininess=48.0,
        metallic=0.0,
        roughness=0.22,
        ior=1.54,
    ),
    "wood": MaterialAppearance(
        name="wood",
        albedo_rgb=(0.58, 0.39, 0.22),
        ambient=0.24,
        diffuse=0.80,
        specular=0.12,
        shininess=14.0,
        metallic=0.0,
        roughness=0.62,
        ior=1.50,
    ),
}

DEFAULT_APPEARANCE = MaterialAppearance(
    name="default",
    albedo_rgb=(0.65, 0.65, 0.65),
    ambient=0.22,
    diffuse=0.72,
    specular=0.30,
    shininess=32.0,
    metallic=0.0,
    roughness=0.45,
)


def get_material_appearance(material: str) -> MaterialAppearance:
    """Return optical properties for a Track B material name (case-insensitive)."""
    return MATERIAL_APPEARANCE.get(material.strip().lower(), DEFAULT_APPEARANCE)


# =============================================================================
# Configuration & Result Data Structures
# =============================================================================


@dataclass
class RenderConfig:
    """Configuration for multi-view Track B rendering."""

    background_rgb: Tuple[int, int, int] = (245, 246, 248)
    near_clip_m: float = 1e-4
    far_clip_m: float = 100.0
    backface_cull: bool = True
    smooth_shading: bool = True
    crease_angle_deg: float = 38.0
    save_depth_npy: bool = True
    save_depth_png: bool = True
    depth_png_scale_mm: float = 1000.0  # 1 unit = 1 mm (or set 10000.0 for 0.1 mm)
    image_width: Optional[int] = None   # Optional override of rig.image_width
    image_height: Optional[int] = None  # Optional override of rig.image_height
    train_stride_eval: Optional[int] = None  # e.g. 8 marks every 8th view as 'eval'


@dataclass
class RenderedView:
    """In-memory outputs for a single rendered view."""

    view_id: int
    rgb: np.ndarray        # (H, W, 3) uint8
    depth_m: np.ndarray    # (H, W) float32 in meters; 0.0 on background
    mask: np.ndarray       # (H, W) uint8 binary {0, 255}
    mask_coverage: float   # Fraction of foreground pixels in [0, 1]
    depth_min_m: float     # Min positive foreground depth (0.0 if empty)
    depth_max_m: float     # Max positive foreground depth (0.0 if empty)


@dataclass
class RenderedRigSummary:
    """Disk export summary for a rendered multi-view camera rig."""

    object_id: str
    rig_name: str
    num_views: int
    image_width: int
    image_height: int
    output_dir: Path
    transforms_path: Path
    image_paths: List[Path] = field(default_factory=list)
    mask_paths: List[Path] = field(default_factory=list)
    depth_npy_paths: List[Path] = field(default_factory=list)
    depth_png_paths: List[Path] = field(default_factory=list)
    min_mask_coverage: float = 0.0
    max_mask_coverage: float = 0.0
    global_depth_min_m: float = 0.0
    global_depth_max_m: float = 0.0


# =============================================================================
# Coordinate & Camera Utilities
# =============================================================================

_OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def opencv_c2w_to_opengl_c2w(c2w_opencv: np.ndarray) -> np.ndarray:
    """Convert OpenCV camera-to-world (+X right, +Y down, +Z forward) to OpenGL/NeRF (+X right, +Y up, -Z forward)."""
    mat = np.asarray(c2w_opencv, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) c2w matrix, got {mat.shape}")
    return mat @ _OPENCV_TO_OPENGL


def opengl_c2w_to_opencv_c2w(c2w_opengl: np.ndarray) -> np.ndarray:
    """Convert OpenGL/NeRF camera-to-world to OpenCV camera-to-world."""
    mat = np.asarray(c2w_opengl, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) c2w matrix, got {mat.shape}")
    return mat @ _OPENCV_TO_OPENGL


def resolve_rig_intrinsics(
    rig: CameraRig,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Tuple[int, int, np.ndarray]:
    """Resolve target resolution and scaled 3x3 pinhole intrinsics matrix K."""
    w = int(image_width) if image_width is not None else int(rig.image_width)
    h = int(image_height) if image_height is not None else int(rig.image_height)
    K = np.asarray(rig.intrinsics, dtype=np.float64).copy()
    if w != rig.image_width or h != rig.image_height:
        sx = float(w) / float(rig.image_width)
        sy = float(h) / float(rig.image_height)
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
    return w, h, K


def build_transforms_json_dict(
    object_id: str,
    rig: CameraRig,
    image_width: int,
    image_height: int,
    K: np.ndarray,
    frame_records: Sequence[Dict[str, Any]],
    background_rgb: Tuple[int, int, int] = (245, 246, 248),
    depth_png_scale_mm: float = 1000.0,
) -> Dict[str, Any]:
    """Construct a Nerfstudio / 3DGS / 2DGS / NeuS2-compatible transforms.json dict."""
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    camera_angle_x = float(2.0 * math.atan(0.5 * image_width / fx))
    camera_angle_y = float(2.0 * math.atan(0.5 * image_height / fy))

    return {
        "object_id": object_id,
        "rig_name": rig.rig_name,
        "num_views": len(frame_records),
        "camera_model": "OPENCV",
        "coordinate_convention": "opengl_nerf_transform_matrix_with_opencv_c2w_w2c",
        "fl_x": fx,
        "fl_y": fy,
        "cx": cx,
        "cy": cy,
        "w": int(image_width),
        "h": int(image_height),
        "camera_angle_x": camera_angle_x,
        "camera_angle_y": camera_angle_y,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "intrinsics": [[float(v) for v in row] for row in K],
        "depth_unit": "meters",
        "depth_png_scale_mm": float(depth_png_scale_mm),
        "background_rgb": [int(c) for c in background_rgb],
        "frames": list(frame_records),
    }


# =============================================================================
# Geometry Preparation (Crease-Aware Corner Normals & Scene Packing)
# =============================================================================


@dataclass
class _PackedScene:
    """Flattened multi-part triangle buffers for fast vectorized software rasterization."""

    vertices: np.ndarray         # (V, 3) float64 world positions
    faces: np.ndarray            # (F, 3) int64 vertex indices
    corner_normals: np.ndarray   # (F, 3, 3) float64 outward unit normals per face corner
    face_normals: np.ndarray     # (F, 3) float64 outward unit face normals
    face_part_idx: np.ndarray    # (F,) int32 part index per face
    part_appearances: List[MaterialAppearance]


def _compute_corner_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    smooth_shading: bool = True,
    crease_angle_deg: float = 38.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals (F, 3) and crease-aware corner normals (F, 3, 3)."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-15, norms, 1.0)
    face_normals = cross / safe_norms

    if not smooth_shading:
        corner_normals = np.repeat(face_normals[:, None, :], 3, axis=1)
        return face_normals, corner_normals

    # Area-weighted smooth vertex normals with optional crease preservation
    n_verts = vertices.shape[0]
    n_faces = faces.shape[0]
    v_accum = np.zeros((n_verts, 3), dtype=np.float64)
    # Accumulate area-weighted cross products onto each vertex
    np.add.at(v_accum, faces[:, 0], cross)
    np.add.at(v_accum, faces[:, 1], cross)
    np.add.at(v_accum, faces[:, 2], cross)
    v_lens = np.linalg.norm(v_accum, axis=1, keepdims=True)
    v_smooth = v_accum / np.where(v_lens > 1e-15, v_lens, 1.0)

    # Gather per-corner smooth normals and fall back to crisp face normal across sharp creases
    corner_smooth = v_smooth[faces]  # (F, 3, 3)
    cos_thresh = math.cos(math.radians(float(crease_angle_deg)))
    dots = np.sum(corner_smooth * face_normals[:, None, :], axis=2)  # (F, 3)
    use_smooth = dots >= cos_thresh

    corner_normals = np.where(
        use_smooth[:, :, None],
        corner_smooth,
        np.broadcast_to(face_normals[:, None, :], (n_faces, 3, 3)),
    )
    cn_lens = np.linalg.norm(corner_normals, axis=2, keepdims=True)
    corner_normals = corner_normals / np.where(cn_lens > 1e-15, cn_lens, 1.0)
    return face_normals, corner_normals


def _pack_parts_for_rasterization(
    parts: Sequence[MeshData],
    smooth_shading: bool = True,
    crease_angle_deg: float = 38.0,
) -> _PackedScene:
    """Pack one or more Track B ``MeshData`` parts into contiguous rasterization arrays."""
    if not parts:
        raise ValueError("Cannot render an object with zero mesh parts.")

    verts_list: List[np.ndarray] = []
    faces_list: List[np.ndarray] = []
    fn_list: List[np.ndarray] = []
    cn_list: List[np.ndarray] = []
    part_idx_list: List[np.ndarray] = []
    appearances: List[MaterialAppearance] = []

    v_offset = 0
    for p_idx, part in enumerate(parts):
        v = np.asarray(part.vertices, dtype=np.float64)
        f = np.asarray(part.faces, dtype=np.int64)
        if v.shape[0] == 0 or f.shape[0] == 0:
            continue
        fn, cn = _compute_corner_normals(
            v,
            f,
            smooth_shading=smooth_shading,
            crease_angle_deg=crease_angle_deg,
        )
        verts_list.append(v)
        faces_list.append(f + v_offset)
        fn_list.append(fn)
        cn_list.append(cn)
        part_idx_list.append(np.full(f.shape[0], p_idx, dtype=np.int32))
        appearances.append(get_material_appearance(part.material))
        v_offset += v.shape[0]

    if not faces_list:
        raise ValueError("All mesh parts are empty.")

    return _PackedScene(
        vertices=np.vstack(verts_list),
        faces=np.vstack(faces_list),
        corner_normals=np.vstack(cn_list),
        face_normals=np.vstack(fn_list),
        face_part_idx=np.concatenate(part_idx_list),
        part_appearances=appearances,
    )


# =============================================================================
# Backend 1: Fast Pure-NumPy / PIL Triangle Software Rasterizer
# =============================================================================


class SoftwareTriangleRasterizer:
    """Pure-NumPy + Pillow multi-view triangle rasterizer with deferred Phong shading.

    Produces:
    - Photometrically shaded RGB images (3-point camera-relative studio rig + hemisphere ambient)
    - Exact perspective-correct z-buffer depth maps in meters (float32, 0.0 on background)
    - Exact binary foreground silhouette masks (uint8 {0, 255})
    - Nerfstudio / 3DGS / 2DGS / NeuS2-compatible ``transforms.json``
    """

    def __init__(self, config: Optional[RenderConfig] = None) -> None:
        self.config = config or RenderConfig()

        # Three-point studio lighting directions defined in camera space (+X right, +Y down, +Z forward)
        # Light vectors point FROM surface TOWARD the light source.
        self._lights_cam: List[Tuple[np.ndarray, np.ndarray]] = [
            # Key light: upper-right-front warm white
            (
                self._unit([0.48, -0.58, -0.66]),
                np.array([1.00, 0.98, 0.94], dtype=np.float32),
            ),
            # Fill light: soft cool left-front
            (
                self._unit([-0.72, -0.25, -0.65]),
                np.array([0.42, 0.46, 0.54], dtype=np.float32),
            ),
            # Rim light: subtle upper-back-left edge highlight
            (
                self._unit([-0.30, -0.82, 0.49]),
                np.array([0.28, 0.30, 0.34], dtype=np.float32),
            ),
        ]

    @staticmethod
    def _unit(vec: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vec, dtype=np.float32)
        n = float(np.linalg.norm(arr))
        return arr / max(n, 1e-8)

    def render_view_from_scene(
        self,
        scene: _PackedScene,
        pose: CameraPose,
        K: np.ndarray,
        image_width: int,
        image_height: int,
    ) -> RenderedView:
        """Rasterize one calibrated view from a pre-packed ``_PackedScene``."""
        cfg = self.config
        W = int(image_width)
        H = int(image_height)

        w2c = np.asarray(pose.w2c, dtype=np.float64)
        R = w2c[:3, :3]
        t = w2c[:3, 3]

        # Transform vertices to OpenCV camera space (+X right, +Y down, +Z forward)
        v_cam = scene.vertices @ R.T + t[None, :]  # (V, 3)

        faces = scene.faces
        p0 = v_cam[faces[:, 0]]
        p1 = v_cam[faces[:, 1]]
        p2 = v_cam[faces[:, 2]]

        z0 = p0[:, 2]
        z1 = p1[:, 2]
        z2 = p2[:, 2]

        # Frustum near/far clip check (keep triangles entirely inside [near, far])
        valid = (
            (z0 > cfg.near_clip_m)
            & (z1 > cfg.near_clip_m)
            & (z2 > cfg.near_clip_m)
            & (z0 < cfg.far_clip_m)
            & (z1 < cfg.far_clip_m)
            & (z2 < cfg.far_clip_m)
        )

        # Backface culling in 3D camera space: front-facing iff dot(n_cam, p0) < 0
        if cfg.backface_cull:
            n_cam_face = scene.face_normals @ R.T
            front_facing = np.einsum("ij,ij->i", n_cam_face, p0) < 0.0
            valid &= front_facing

        vis_idx = np.flatnonzero(valid)

        # Allocate G-buffers
        z_buf = np.full((H, W), np.inf, dtype=np.float32)
        tri_buf = np.full((H, W), -1, dtype=np.int32)
        bary0_buf = np.zeros((H, W), dtype=np.float32)
        bary1_buf = np.zeros((H, W), dtype=np.float32)

        if vis_idx.size > 0:
            fx = float(K[0, 0])
            fy = float(K[1, 1])
            cx = float(K[0, 2])
            cy = float(K[1, 2])

            vp0 = p0[vis_idx]
            vp1 = p1[vis_idx]
            vp2 = p2[vis_idx]

            inv_z0 = 1.0 / vp0[:, 2]
            inv_z1 = 1.0 / vp1[:, 2]
            inv_z2 = 1.0 / vp2[:, 2]

            u0 = fx * vp0[:, 0] * inv_z0 + cx
            v0 = fy * vp0[:, 1] * inv_z0 + cy
            u1 = fx * vp1[:, 0] * inv_z1 + cx
            v1 = fy * vp1[:, 1] * inv_z1 + cy
            u2 = fx * vp2[:, 0] * inv_z2 + cx
            v2 = fy * vp2[:, 1] * inv_z2 + cy

            # Compute integer pixel bounding boxes for all visible triangles
            min_x = np.maximum(0, np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32))
            max_x = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32))
            min_y = np.maximum(0, np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32))
            max_y = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32))

            # Signed 2x screen-space triangle area
            area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
            on_screen = (min_x <= max_x) & (min_y <= max_y) & (np.abs(area2) > 1e-9)

            keep = np.flatnonzero(on_screen)

            # Precompute pixel center coordinate arrays
            xs_all = np.arange(W, dtype=np.float64) + 0.5
            ys_all = np.arange(H, dtype=np.float64) + 0.5
            edge_eps = -1e-6  # Tiny overlap prevents seam cracks between adjacent triangles

            # Front-to-back sort improves early-z rejection
            if keep.size > 0:
                mean_z = (vp0[keep, 2] + vp1[keep, 2] + vp2[keep, 2]) * (1.0 / 3.0)
                order = np.argsort(mean_z)
                keep = keep[order]

            for local_i in keep:
                tri_id = int(vis_idx[local_i])
                x0 = int(min_x[local_i])
                x1 = int(max_x[local_i]) + 1
                y0 = int(min_y[local_i])
                y1 = int(max_y[local_i]) + 1

                px = xs_all[x0:x1][None, :]  # (1, bw)
                py = ys_all[y0:y1][:, None]  # (bh, 1)

                ax, ay = float(u0[local_i]), float(v0[local_i])
                bx, by = float(u1[local_i]), float(v1[local_i])
                cx_t, cy_t = float(u2[local_i]), float(v2[local_i])
                inv_area = 1.0 / float(area2[local_i])

                # Barycentric weights in screen space
                w0 = ((bx - px) * (cy_t - py) - (by - py) * (cx_t - px)) * inv_area
                w1 = ((cx_t - px) * (ay - py) - (cy_t - py) * (ax - px)) * inv_area
                w2 = 1.0 - w0 - w1

                inside = (w0 >= edge_eps) & (w1 >= edge_eps) & (w2 >= edge_eps)
                if not np.any(inside):
                    continue

                iz0 = float(inv_z0[local_i])
                iz1 = float(inv_z1[local_i])
                iz2 = float(inv_z2[local_i])

                # Perspective-correct depth: 1/z is linear in screen space
                inv_z_pix = w0 * iz0 + w1 * iz1 + w2 * iz2
                z_pix = (1.0 / np.maximum(inv_z_pix, 1e-12)).astype(np.float32)

                z_slice = z_buf[y0:y1, x0:x1]
                update = inside & (z_pix < z_slice)
                if not np.any(update):
                    continue

                # Perspective-correct barycentric weights for attribute interpolation
                z_upd = z_pix[update]
                pw0 = (w0[update] * iz0 * z_upd).astype(np.float32)
                pw1 = (w1[update] * iz1 * z_upd).astype(np.float32)

                z_slice[update] = z_upd
                tri_buf[y0:y1, x0:x1][update] = tri_id
                bary0_buf[y0:y1, x0:x1][update] = pw0
                bary1_buf[y0:y1, x0:x1][update] = pw1

        # Deferred per-pixel Phong shading over foreground pixels only
        fg = tri_buf >= 0
        mask_u8 = np.zeros((H, W), dtype=np.uint8)
        depth_m = np.zeros((H, W), dtype=np.float32)
        rgb_u8 = np.empty((H, W, 3), dtype=np.uint8)
        rgb_u8[:, :, 0] = cfg.background_rgb[0]
        rgb_u8[:, :, 1] = cfg.background_rgb[1]
        rgb_u8[:, :, 2] = cfg.background_rgb[2]

        fg_count = int(np.count_nonzero(fg))
        if fg_count > 0:
            mask_u8[fg] = 255
            depth_fg = z_buf[fg]
            depth_m[fg] = depth_fg

            tri_fg = tri_buf[fg]
            bw0 = bary0_buf[fg][:, None]
            bw1 = bary1_buf[fg][:, None]
            bw2 = np.clip(1.0 - bw0 - bw1, 0.0, 1.0)

            # Perspective-correct interpolated camera-space position & unit normal
            R32 = R.astype(np.float32)
            v_cam32 = v_cam.astype(np.float32)
            f_fg = faces[tri_fg]
            pos_fg = (
                bw0 * v_cam32[f_fg[:, 0]]
                + bw1 * v_cam32[f_fg[:, 1]]
                + bw2 * v_cam32[f_fg[:, 2]]
            )

            cn_world = scene.corner_normals[tri_fg].astype(np.float32)  # (K, 3, 3)
            n_world = bw0 * cn_world[:, 0, :] + bw1 * cn_world[:, 1, :] + bw2 * cn_world[:, 2, :]
            n_cam = n_world @ R32.T
            n_len = np.linalg.norm(n_cam, axis=1, keepdims=True)
            n_cam = n_cam / np.maximum(n_len, 1e-8)

            # Ensure normal faces the viewer if backface culling is disabled
            view_dir = -pos_fg
            view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
            if not cfg.backface_cull:
                flip = np.einsum("ij,ij->i", n_cam, view_dir) < 0.0
                n_cam[flip] *= -1.0

            # Per-pixel material lookup
            part_ids = scene.face_part_idx[tri_fg]
            albedo_lut = np.array([m.albedo_rgb for m in scene.part_appearances], dtype=np.float32)
            amb_lut = np.array([m.ambient for m in scene.part_appearances], dtype=np.float32)
            diff_lut = np.array([m.diffuse for m in scene.part_appearances], dtype=np.float32)
            spec_lut = np.array([m.specular for m in scene.part_appearances], dtype=np.float32)
            shin_lut = np.array([m.shininess for m in scene.part_appearances], dtype=np.float32)
            metal_lut = np.array([m.metallic for m in scene.part_appearances], dtype=np.float32)

            albedo = albedo_lut[part_ids]         # (K, 3)
            k_amb = amb_lut[part_ids][:, None]    # (K, 1)
            k_diff = diff_lut[part_ids][:, None]
            k_spec = spec_lut[part_ids][:, None]
            shininess = shin_lut[part_ids][:, None]
            metallic = metal_lut[part_ids][:, None]

            # Hemisphere ambient term (slightly brighter on upward-facing surfaces in world Z)
            world_up_cam = (R32 @ np.array([0.0, 0.0, 1.0], dtype=np.float32))
            hemi = 0.5 + 0.5 * np.clip(n_cam @ world_up_cam, -1.0, 1.0)[:, None]
            ambient_rgb = k_amb * (0.70 + 0.30 * hemi) * albedo

            # Accumulate Blinn-Phong diffuse + specular across 3-point studio lights
            color_lin = ambient_rgb.copy()
            spec_tint = (1.0 - metallic) * 1.0 + metallic * albedo
            for light_dir, light_col in self._lights_cam:
                ndotl = np.clip(n_cam @ light_dir, 0.0, 1.0)[:, None]
                # Half-vector for Blinn-Phong specular highlight
                half_vec = view_dir + light_dir[None, :]
                half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-8)
                ndoth = np.clip(np.einsum("ij,ij->i", n_cam, half_vec), 0.0, 1.0)[:, None]
                spec_pow = np.where(ndotl > 0.0, np.power(ndoth, shininess), 0.0)
                color_lin += light_col[None, :] * (
                    k_diff * ndotl * albedo + k_spec * spec_pow * spec_tint
                )

            # Soft Reinhard-style highlight rolloff + sRGB clamp
            color_lin = color_lin / (1.0 + 0.15 * np.maximum(color_lin - 0.85, 0.0))
            color_u8 = np.clip(np.round(color_lin * 255.0), 0.0, 255.0).astype(np.uint8)
            rgb_u8[fg] = color_u8

            d_min = float(np.min(depth_fg))
            d_max = float(np.max(depth_fg))
        else:
            d_min = 0.0
            d_max = 0.0

        return RenderedView(
            view_id=int(pose.view_id),
            rgb=rgb_u8,
            depth_m=depth_m,
            mask=mask_u8,
            mask_coverage=float(fg_count) / float(W * H),
            depth_min_m=d_min,
            depth_max_m=d_max,
        )

    def render_rig(
        self,
        cad_obj: TrackBCADObject,
        rig: Union[CameraRig, Literal["30", "12"], int] = 30,
        output_dir: Optional[Union[Path, str]] = None,
    ) -> Tuple[List[RenderedView], Optional[RenderedRigSummary]]:
        """Render all views of a 30-view or 12-view rig for a ``TrackBCADObject``.

        If ``output_dir`` is provided, writes:
        - ``images/view_XXX.png`` (RGB)
        - ``masks/view_XXX.png`` (binary silhouette {0, 255})
        - ``depths/view_XXX.npy`` (exact float32 depth in meters)
        - ``depths/view_XXX_mm.png`` (16-bit PNG depth in scaled millimeters)
        - ``transforms.json``
        """
        resolved_rig = _resolve_camera_rig(cad_obj, rig)
        w, h, K = resolve_rig_intrinsics(
            resolved_rig,
            image_width=self.config.image_width,
            image_height=self.config.image_height,
        )
        scene = _pack_parts_for_rasterization(
            cad_obj.parts,
            smooth_shading=self.config.smooth_shading,
            crease_angle_deg=self.config.crease_angle_deg,
        )

        rendered_views: List[RenderedView] = []
        for pose in resolved_rig.poses:
            rendered_views.append(
                self.render_view_from_scene(
                    scene=scene,
                    pose=pose,
                    K=K,
                    image_width=w,
                    image_height=h,
                )
            )

        if output_dir is None:
            return rendered_views, None

        out_root = Path(output_dir)
        img_dir = out_root / "images"
        mask_dir = out_root / "masks"
        depth_dir = out_root / "depths"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)

        frame_records: List[Dict[str, Any]] = []
        image_paths: List[Path] = []
        mask_paths: List[Path] = []
        depth_npy_paths: List[Path] = []
        depth_png_paths: List[Path] = []

        for pose, rv in zip(resolved_rig.poses, rendered_views):
            stem = f"view_{rv.view_id:03d}"
            img_rel = f"images/{stem}.png"
            mask_rel = f"masks/{stem}.png"
            depth_npy_rel = f"depths/{stem}.npy"
            depth_png_rel = f"depths/{stem}_mm.png"

            img_path = out_root / img_rel
            mask_path = out_root / mask_rel
            Image.fromarray(rv.rgb, mode="RGB").save(img_path)
            Image.fromarray(rv.mask, mode="L").save(mask_path)
            image_paths.append(img_path)
            mask_paths.append(mask_path)

            if self.config.save_depth_npy:
                d_npy_path = out_root / depth_npy_rel
                np.save(d_npy_path, rv.depth_m.astype(np.float32))
                depth_npy_paths.append(d_npy_path)

            if self.config.save_depth_png:
                d_png_path = out_root / depth_png_rel
                scaled = np.clip(
                    np.round(rv.depth_m * float(self.config.depth_png_scale_mm)),
                    0.0,
                    65535.0,
                ).astype(np.uint16)
                Image.fromarray(scaled, mode="I;16").save(d_png_path)
                depth_png_paths.append(d_png_path)

            c2w_cv = np.asarray(pose.c2w, dtype=np.float64)
            w2c_cv = np.asarray(pose.w2c, dtype=np.float64)
            c2w_gl = opencv_c2w_to_opengl_c2w(c2w_cv)

            split_label = "train"
            if self.config.train_stride_eval and self.config.train_stride_eval > 0:
                if rv.view_id % self.config.train_stride_eval == 0:
                    split_label = "eval"

            frame_entry: Dict[str, Any] = {
                "view_id": int(rv.view_id),
                "split": split_label,
                "file_path": img_rel,
                "mask_path": mask_rel,
                "depth_file_path": depth_npy_rel if self.config.save_depth_npy else depth_png_rel,
                "transform_matrix": [[float(v) for v in row] for row in c2w_gl],
                "c2w_opencv": [[float(v) for v in row] for row in c2w_cv],
                "w2c_opencv": [[float(v) for v in row] for row in w2c_cv],
                "azimuth_deg": float(pose.azimuth_deg),
                "elevation_deg": float(pose.elevation_deg),
                "radius_m": float(pose.radius_m),
                "mask_coverage": float(rv.mask_coverage),
                "depth_min_m": float(rv.depth_min_m),
                "depth_max_m": float(rv.depth_max_m),
            }
            if self.config.save_depth_png:
                frame_entry["depth_png_path"] = depth_png_rel
            frame_records.append(frame_entry)

        transforms_payload = build_transforms_json_dict(
            object_id=cad_obj.object_id,
            rig=resolved_rig,
            image_width=w,
            image_height=h,
            K=K,
            frame_records=frame_records,
            background_rgb=self.config.background_rgb,
            depth_png_scale_mm=self.config.depth_png_scale_mm,
        )
        transforms_path = out_root / "transforms.json"
        transforms_path.write_text(
            json.dumps(transforms_payload, indent=2) + "\n",
            encoding="utf-8",
        )

        coverages = [rv.mask_coverage for rv in rendered_views]
        pos_mins = [rv.depth_min_m for rv in rendered_views if rv.depth_min_m > 0.0]
        pos_maxs = [rv.depth_max_m for rv in rendered_views if rv.depth_max_m > 0.0]

        summary = RenderedRigSummary(
            object_id=cad_obj.object_id,
            rig_name=resolved_rig.rig_name,
            num_views=len(rendered_views),
            image_width=w,
            image_height=h,
            output_dir=out_root,
            transforms_path=transforms_path,
            image_paths=image_paths,
            mask_paths=mask_paths,
            depth_npy_paths=depth_npy_paths,
            depth_png_paths=depth_png_paths,
            min_mask_coverage=float(min(coverages)) if coverages else 0.0,
            max_mask_coverage=float(max(coverages)) if coverages else 0.0,
            global_depth_min_m=float(min(pos_mins)) if pos_mins else 0.0,
            global_depth_max_m=float(max(pos_maxs)) if pos_maxs else 0.0,
        )
        return rendered_views, summary


def _resolve_camera_rig(
    cad_obj: TrackBCADObject,
    rig: Union[CameraRig, Literal["30", "12"], int],
) -> CameraRig:
    """Resolve rig argument (CameraRig, 30, 12, '30', '12') to a ``CameraRig``."""
    if isinstance(rig, CameraRig):
        return rig
    key = str(rig).strip().lower()
    if key in ("30", "hemisphere_30"):
        return cad_obj.camera_rig_30
    if key in ("12", "hemisphere_12"):
        return cad_obj.camera_rig_12
    raise ValueError(f"Unsupported rig selector '{rig}'; expected CameraRig, 30, or 12.")


def render_track_b_object(
    cad_obj: TrackBCADObject,
    output_dir: Union[Path, str],
    rigs: Sequence[Union[int, str]] = (30, 12),
    config: Optional[RenderConfig] = None,
) -> Dict[str, RenderedRigSummary]:
    """Convenience helper to render 30-view and/or 12-view rigs for a Track B object."""
    rasterizer = SoftwareTriangleRasterizer(config=config)
    root = Path(output_dir) / cad_obj.object_id
    summaries: Dict[str, RenderedRigSummary] = {}
    for rig_sel in rigs:
        resolved = _resolve_camera_rig(cad_obj, rig_sel)  # type: ignore[arg-type]
        rig_dir = root / resolved.rig_name
        _, summary = rasterizer.render_rig(cad_obj, rig=resolved, output_dir=rig_dir)
        assert summary is not None
        summaries[resolved.rig_name] = summary
    return summaries


# =============================================================================
# Backend 2: Headless Blender CLI Script Generator (Cycles / EEVEE)
# =============================================================================


@dataclass
class BlenderRenderConfig:
    """Configuration for generated headless Blender Cycles/EEVEE render scripts."""

    engine: Literal["CYCLES", "EEVEE"] = "CYCLES"
    samples: int = 64
    device: Literal["AUTO", "CPU", "CUDA", "OPTIX", "HIP"] = "AUTO"
    use_denoising: bool = True
    transparent_background: bool = False
    background_rgb: Tuple[float, float, float] = (0.96, 0.965, 0.973)
    depth_png_scale_mm: float = 1000.0
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    export_obj_meshes: bool = True


def export_blender_render_script(
    cad_obj: TrackBCADObject,
    output_dir: Union[Path, str],
    script_path: Optional[Union[Path, str]] = None,
    rigs: Sequence[Union[int, str]] = (30, 12),
    blender_config: Optional[BlenderRenderConfig] = None,
) -> Path:
    """Generate a standalone headless Blender CLI render script for a ``TrackBCADObject``.

    Exports part meshes (Wavefront OBJ) and a scene specification JSON alongside
    the generated script so the script can be executed directly with:

        ``blender --background --python <script_path>``

    The script supports both Cycles (CPU/CUDA/OPTIX/HIP) and EEVEE (auto-handling
    Blender 3.x ``BLENDER_EEVEE`` vs Blender 4.x ``BLENDER_EEVEE_NEXT``), sets up
    Principled BSDF materials, 3-point studio area lighting, exact pinhole camera
    intrinsics, and exports RGB PNGs, binary silhouette masks, exact float32 depth
    maps (``.npy`` + 16-bit PNG), and ``transforms.json``.
    """
    bcfg = blender_config or BlenderRenderConfig()
    out_root = Path(output_dir).resolve()
    obj_root = out_root / cad_obj.object_id
    mesh_dir = obj_root / "blender_meshes"
    obj_root.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)

    parts_spec: List[Dict[str, Any]] = []
    for part in cad_obj.parts:
        obj_file = mesh_dir / f"{part.part_name}.obj"
        if bcfg.export_obj_meshes or not obj_file.exists():
            part.export_obj(obj_file)
        app = get_material_appearance(part.material)
        parts_spec.append(
            {
                "part_name": part.part_name,
                "material": part.material,
                "mesh_path": str(obj_file),
                "appearance": dataclasses.asdict(app),
            }
        )

    rigs_spec: List[Dict[str, Any]] = []
    for rig_sel in rigs:
        rig_obj = _resolve_camera_rig(cad_obj, rig_sel)  # type: ignore[arg-type]
        w, h, K = resolve_rig_intrinsics(
            rig_obj,
            image_width=bcfg.image_width,
            image_height=bcfg.image_height,
        )
        poses_payload = []
        for pose in rig_obj.poses:
            c2w_cv = np.asarray(pose.c2w, dtype=np.float64)
            c2w_gl = opencv_c2w_to_opengl_c2w(c2w_cv)
            poses_payload.append(
                {
                    "view_id": int(pose.view_id),
                    "azimuth_deg": float(pose.azimuth_deg),
                    "elevation_deg": float(pose.elevation_deg),
                    "radius_m": float(pose.radius_m),
                    "c2w_opengl": [[float(v) for v in row] for row in c2w_gl],
                    "c2w_opencv": [[float(v) for v in row] for row in c2w_cv],
                    "w2c_opencv": [[float(v) for v in row] for row in pose.w2c],
                }
            )
        rigs_spec.append(
            {
                "rig_name": rig_obj.rig_name,
                "num_views": len(poses_payload),
                "image_width": w,
                "image_height": h,
                "intrinsics": [[float(v) for v in row] for row in K],
                "output_dir": str(obj_root / rig_obj.rig_name),
                "poses": poses_payload,
            }
        )

    scene_spec = {
        "object_id": cad_obj.object_id,
        "name": cad_obj.name,
        "category": cad_obj.category,
        "bbox_min_m": list(cad_obj.physics.bbox_min_m),
        "bbox_max_m": list(cad_obj.physics.bbox_max_m),
        "parts": parts_spec,
        "rigs": rigs_spec,
        "blender_config": dataclasses.asdict(bcfg),
    }
    spec_path = obj_root / "blender_scene_spec.json"
    spec_path.write_text(json.dumps(scene_spec, indent=2) + "\n", encoding="utf-8")

    target_script = (
        Path(script_path).resolve()
        if script_path is not None
        else (obj_root / f"render_{cad_obj.object_id}_blender.py")
    )
    target_script.parent.mkdir(parents=True, exist_ok=True)

    script_body = _render_blender_script_template(spec_path=spec_path)
    target_script.write_text(script_body, encoding="utf-8")
    return target_script


def _render_blender_script_template(spec_path: Path) -> str:
    """Return the standalone headless Blender Python script source."""
    spec_literal = repr(str(spec_path))
    return textwrap.dedent(
        f'''\
        #!/usr/bin/env python3
        """Auto-generated headless Blender multi-view renderer for PhysCert-3D Track B.

        Usage:
            blender --background --python {spec_path.parent / ("render_" + spec_path.parent.name + "_blender.py")}
        """

        import json
        import math
        import os
        import sys
        from pathlib import Path

        import bpy
        import numpy as np
        from mathutils import Matrix, Vector

        DEFAULT_SPEC_PATH = Path({spec_literal})


        def _parse_spec_path() -> Path:
            argv = sys.argv
            if "--" in argv:
                extra = argv[argv.index("--") + 1 :]
                if extra:
                    return Path(extra[0])
            return DEFAULT_SPEC_PATH


        def _clear_scene() -> None:
            bpy.ops.wm.read_factory_settings(use_empty=True)


        def _configure_render_engine(scene: bpy.types.Scene, bcfg: dict) -> None:
            engine = str(bcfg.get("engine", "CYCLES")).upper()
            if engine == "CYCLES":
                scene.render.engine = "CYCLES"
                scene.cycles.samples = int(bcfg.get("samples", 64))
                scene.cycles.use_denoising = bool(bcfg.get("use_denoising", True))
                device = str(bcfg.get("device", "AUTO")).upper()
                prefs = bpy.context.preferences.addons.get("cycles")
                if prefs is not None and device != "CPU":
                    cprefs = prefs.preferences
                    for backend in ("OPTIX", "CUDA", "HIP") if device == "AUTO" else (device,):
                        try:
                            cprefs.compute_device_type = backend
                            cprefs.get_devices()
                            gpu_found = False
                            for dev in cprefs.devices:
                                if dev.type == backend:
                                    dev.use = True
                                    gpu_found = True
                            if gpu_found:
                                scene.cycles.device = "GPU"
                                break
                        except Exception:
                            continue
                    else:
                        scene.cycles.device = "CPU"
                else:
                    scene.cycles.device = "CPU"
            else:
                # Auto-select Blender 4.x BLENDER_EEVEE_NEXT or 3.x BLENDER_EEVEE
                available = [
                    item.identifier
                    for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
                ]
                scene.render.engine = (
                    "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in available else "BLENDER_EEVEE"
                )
                if hasattr(scene, "eevee"):
                    scene.eevee.taa_render_samples = int(bcfg.get("samples", 64))

            scene.render.film_transparent = True
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGBA"
            scene.render.image_settings.color_depth = "8"
            scene.view_settings.view_transform = "Standard"


        def _make_principled_material(name: str, app: dict) -> bpy.types.Material:
            mat = bpy.data.materials.new(name=name)
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = nt.nodes.get("Principled BSDF")
            if bsdf is None:
                bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
            albedo = app.get("albedo_rgb", [0.65, 0.65, 0.65])
            bsdf.inputs["Base Color"].default_value = (
                float(albedo[0]),
                float(albedo[1]),
                float(albedo[2]),
                1.0,
            )
            bsdf.inputs["Metallic"].default_value = float(app.get("metallic", 0.0))
            bsdf.inputs["Roughness"].default_value = float(app.get("roughness", 0.45))
            if "IOR" in bsdf.inputs:
                bsdf.inputs["IOR"].default_value = float(app.get("ior", 1.45))
            transmission = float(app.get("transmission", 0.0))
            for key in ("Transmission Weight", "Transmission"):
                if key in bsdf.inputs:
                    bsdf.inputs[key].default_value = transmission
                    break
            return mat


        def _import_obj_identity(mesh_path: str, part_name: str, material: bpy.types.Material) -> None:
            before = set(bpy.data.objects)
            if hasattr(bpy.ops.wm, "obj_import"):
                bpy.ops.wm.obj_import(
                    filepath=mesh_path,
                    forward_axis="Y",
                    up_axis="Z",
                )
            else:
                bpy.ops.import_scene.obj(
                    filepath=mesh_path,
                    axis_forward="Y",
                    axis_up="Z",
                )
            imported = [obj for obj in bpy.data.objects if obj not in before]
            for obj in imported:
                obj.name = part_name
                obj.matrix_world = Matrix.Identity(4)
                if obj.data is not None and hasattr(obj.data, "materials"):
                    obj.data.materials.clear()
                    obj.data.materials.append(material)


        def _setup_studio_lighting(scene: bpy.types.Scene, bbox_min: list, bbox_max: list) -> None:
            center = 0.5 * (Vector(bbox_min) + Vector(bbox_max))
            diag = max((Vector(bbox_max) - Vector(bbox_min)).length, 0.1)

            world = bpy.data.worlds.new("StudioWorld")
            scene.world = world
            world.use_nodes = True
            bg_node = world.node_tree.nodes.get("Background")
            if bg_node is not None:
                bg_node.inputs[0].default_value = (0.95, 0.96, 0.98, 1.0)
                bg_node.inputs[1].default_value = 0.45

            lights_cfg = [
                ("KeyLight", Vector((1.6, -1.4, 2.2)) * diag + center, 45.0 * (diag ** 2), (1.0, 0.98, 0.94), 1.4 * diag),
                ("FillLight", Vector((-1.8, -1.0, 1.2)) * diag + center, 22.0 * (diag ** 2), (0.88, 0.93, 1.0), 1.8 * diag),
                ("RimLight", Vector((0.2, 2.0, 1.8)) * diag + center, 28.0 * (diag ** 2), (0.95, 0.97, 1.0), 1.2 * diag),
            ]
            for name, loc, energy, color, size in lights_cfg:
                ldata = bpy.data.lights.new(name=name, type="AREA")
                ldata.energy = float(energy)
                ldata.color = color
                ldata.size = float(size)
                lobj = bpy.data.objects.new(name=name, object_data=ldata)
                scene.collection.objects.link(lobj)
                lobj.location = loc
                direction = center - loc
                lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


        def _setup_compositor(scene: bpy.types.Scene, tmp_dir: Path) -> bpy.types.CompositorNodeOutputFile:
            scene.view_layers[0].use_pass_z = True
            scene.use_nodes = True
            nt = scene.node_tree
            nt.nodes.clear()

            rl = nt.nodes.new("CompositorNodeRLayers")
            comp = nt.nodes.new("CompositorNodeComposite")
            nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

            depth_out = nt.nodes.new("CompositorNodeOutputFile")
            depth_out.base_path = str(tmp_dir)
            depth_out.format.file_format = "OPEN_EXR"
            depth_out.format.color_depth = "32"
            depth_out.file_slots[0].path = "depth_"
            nt.links.new(rl.outputs["Depth"], depth_out.inputs[0])
            return depth_out


        def _set_camera_intrinsics(cam_data: bpy.types.Camera, K: list, w: int, h: int) -> None:
            fx = float(K[0][0])
            fy = float(K[1][1])
            cx = float(K[0][2])
            cy = float(K[1][2])
            sensor_w = 36.0
            cam_data.type = "PERSP"
            cam_data.sensor_fit = "HORIZONTAL"
            cam_data.sensor_width = sensor_w
            cam_data.lens = fx * sensor_w / float(w)
            cam_data.shift_x = (0.5 * w - cx) / float(w)
            cam_data.shift_y = (cy - 0.5 * h) / float(w)
            cam_data.clip_start = 1e-4
            cam_data.clip_end = 100.0
            _ = fy  # Square pixels assumed by Track B rigs


        def main() -> None:
            spec_path = _parse_spec_path()
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            bcfg = spec["blender_config"]

            _clear_scene()
            scene = bpy.context.scene
            _configure_render_engine(scene, bcfg)

            for part in spec["parts"]:
                mat = _make_principled_material(part["part_name"] + "_mat", part["appearance"])
                _import_obj_identity(part["mesh_path"], part["part_name"], mat)

            _setup_studio_lighting(scene, spec["bbox_min_m"], spec["bbox_max_m"])

            cam_data = bpy.data.cameras.new("TrackBCamera")
            cam_obj = bpy.data.objects.new("TrackBCamera", cam_data)
            scene.collection.objects.link(cam_obj)
            scene.camera = cam_obj

            bg_rgb = np.array(bcfg.get("background_rgb", [0.96, 0.965, 0.973]), dtype=np.float32)
            bg_u8 = np.clip(np.round(bg_rgb * 255.0), 0.0, 255.0).astype(np.uint8)
            depth_scale = float(bcfg.get("depth_png_scale_mm", 1000.0))

            for rig in spec["rigs"]:
                out_dir = Path(rig["output_dir"])
                img_dir = out_dir / "images"
                mask_dir = out_dir / "masks"
                depth_dir = out_dir / "depths"
                tmp_dir = out_dir / "_blender_tmp"
                for d in (img_dir, mask_dir, depth_dir, tmp_dir):
                    d.mkdir(parents=True, exist_ok=True)

                w = int(rig["image_width"])
                h = int(rig["image_height"])
                K = rig["intrinsics"]
                scene.render.resolution_x = w
                scene.render.resolution_y = h
                scene.render.resolution_percentage = 100
                _set_camera_intrinsics(cam_data, K, w, h)
                depth_out = _setup_compositor(scene, tmp_dir)

                frames = []
                for pose in rig["poses"]:
                    vid = int(pose["view_id"])
                    stem = f"view_{{vid:03d}}"
                    cam_obj.matrix_world = Matrix(pose["c2w_opengl"])

                    rgba_path = tmp_dir / f"{{stem}}_rgba.png"
                    scene.frame_set(vid)
                    scene.render.filepath = str(rgba_path)
                    depth_out.file_slots[0].path = f"depth_{{vid:03d}}_"
                    bpy.ops.render.render(write_still=True)

                    # Read RGBA image via Blender image API to split RGB and exact binary mask
                    img = bpy.data.images.load(str(rgba_path))
                    pixels = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1]
                    bpy.data.images.remove(img)

                    alpha = pixels[:, :, 3]
                    fg = alpha >= 0.5
                    rgb_f = pixels[:, :, :3]
                    if not bool(bcfg.get("transparent_background", False)):
                        rgb_comp = rgb_f * alpha[:, :, None] + bg_rgb[None, None, :] * (1.0 - alpha[:, :, None])
                    else:
                        rgb_comp = rgb_f
                    rgb_u8 = np.clip(np.round(rgb_comp * 255.0), 0.0, 255.0).astype(np.uint8)
                    mask_u8 = np.where(fg, 255, 0).astype(np.uint8)

                    # Save RGB & mask via Blender image API (zero external Pillow requirement inside Blender)
                    _save_png_from_array(img_dir / f"{{stem}}.png", rgb_u8)
                    _save_png_from_array(mask_dir / f"{{stem}}.png", np.repeat(mask_u8[:, :, None], 3, axis=2))

                    # Read OpenEXR depth pass
                    exr_candidates = sorted(tmp_dir.glob(f"depth_{{vid:03d}}_*.exr"))
                    depth_m = np.zeros((h, w), dtype=np.float32)
                    if exr_candidates:
                        d_img = bpy.data.images.load(str(exr_candidates[-1]))
                        d_pix = np.array(d_img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, 0]
                        bpy.data.images.remove(d_img)
                        valid_d = fg & np.isfinite(d_pix) & (d_pix < 1e4) & (d_pix > 0.0)
                        depth_m[valid_d] = d_pix[valid_d]

                    np.save(depth_dir / f"{{stem}}.npy", depth_m)
                    d_pos = depth_m[depth_m > 0.0]

                    frames.append(
                        {{
                            "view_id": vid,
                            "split": "train",
                            "file_path": f"images/{{stem}}.png",
                            "mask_path": f"masks/{{stem}}.png",
                            "depth_file_path": f"depths/{{stem}}.npy",
                            "transform_matrix": pose["c2w_opengl"],
                            "c2w_opencv": pose["c2w_opencv"],
                            "w2c_opencv": pose["w2c_opencv"],
                            "azimuth_deg": pose["azimuth_deg"],
                            "elevation_deg": pose["elevation_deg"],
                            "radius_m": pose["radius_m"],
                            "mask_coverage": float(np.mean(fg)),
                            "depth_min_m": float(d_pos.min()) if d_pos.size else 0.0,
                            "depth_max_m": float(d_pos.max()) if d_pos.size else 0.0,
                        }}
                    )

                fx = float(K[0][0])
                fy = float(K[1][1])
                transforms = {{
                    "object_id": spec["object_id"],
                    "rig_name": rig["rig_name"],
                    "num_views": len(frames),
                    "camera_model": "OPENCV",
                    "coordinate_convention": "opengl_nerf_transform_matrix_with_opencv_c2w_w2c",
                    "fl_x": fx,
                    "fl_y": fy,
                    "cx": float(K[0][2]),
                    "cy": float(K[1][2]),
                    "w": w,
                    "h": h,
                    "camera_angle_x": float(2.0 * math.atan(0.5 * w / fx)),
                    "camera_angle_y": float(2.0 * math.atan(0.5 * h / fy)),
                    "k1": 0.0,
                    "k2": 0.0,
                    "p1": 0.0,
                    "p2": 0.0,
                    "intrinsics": K,
                    "depth_unit": "meters",
                    "depth_png_scale_mm": depth_scale,
                    "background_rgb": [int(c) for c in bg_u8],
                    "frames": frames,
                }}
                (out_dir / "transforms.json").write_text(
                    json.dumps(transforms, indent=2) + "\\n", encoding="utf-8"
                )


        def _save_png_from_array(path: Path, rgb_u8: np.ndarray) -> None:
            h, w, _ = rgb_u8.shape
            rgba = np.ones((h, w, 4), dtype=np.float32)
            rgba[:, :, :3] = rgb_u8[::-1].astype(np.float32) / 255.0
            img = bpy.data.images.new(name=path.stem, width=w, height=h, alpha=False)
            img.pixels.foreach_set(rgba.ravel())
            img.filepath_raw = str(path)
            img.file_format = "PNG"
            img.save()
            bpy.data.images.remove(img)


        if __name__ == "__main__":
            main()
        '''
    )


def render_with_blender(
    cad_obj: TrackBCADObject,
    output_dir: Union[Path, str],
    rigs: Sequence[Union[int, str]] = (30, 12),
    blender_config: Optional[BlenderRenderConfig] = None,
    blender_executable: str = "blender",
    timeout_s: Optional[int] = None,
) -> Path:
    """Export the Blender script and execute it headlessly via Blender CLI."""
    exe = shutil.which(blender_executable)
    if exe is None:
        raise FileNotFoundError(
            f"Blender executable '{blender_executable}' not found on PATH. "
            "Use SoftwareTriangleRasterizer or call export_blender_render_script() "
            "to generate the script for a Blender-equipped workstation."
        )
    script_path = export_blender_render_script(
        cad_obj=cad_obj,
        output_dir=output_dir,
        rigs=rigs,
        blender_config=blender_config,
    )
    cmd = [exe, "--background", "--python", str(script_path)]
    subprocess.run(cmd, check=True, timeout=timeout_s)
    return script_path


# =============================================================================
# Verification & Self-Test
# =============================================================================


def verify_rendered_rig(
    cad_obj: TrackBCADObject,
    rig_dir: Union[Path, str],
    expected_num_views: int,
    min_mask_coverage: float = 0.002,
) -> Dict[str, Any]:
    """Validate rendered RGB images, binary masks, exact depth maps, and transforms.json."""
    root = Path(rig_dir)
    transforms_path = root / "transforms.json"
    if not transforms_path.exists():
        raise AssertionError(f"Missing transforms.json at {transforms_path}")

    tf = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = tf["frames"]
    if len(frames) != expected_num_views:
        raise AssertionError(f"Expected {expected_num_views} frames, found {len(frames)}")

    W = int(tf["w"])
    H = int(tf["h"])

    # Compute physically valid depth bounds from object bounding box + camera radius
    bmin = np.asarray(cad_obj.physics.bbox_min_m, dtype=np.float64)
    bmax = np.asarray(cad_obj.physics.bbox_max_m, dtype=np.float64)
    bbox_diag = float(np.linalg.norm(bmax - bmin))

    coverages: List[float] = []
    d_mins: List[float] = []
    d_maxs: List[float] = []

    for frame in frames:
        img_path = root / frame["file_path"]
        mask_path = root / frame["mask_path"]
        depth_path = root / frame["depth_file_path"]
        for p in (img_path, mask_path, depth_path):
            if not p.exists():
                raise AssertionError(f"Missing rendered file: {p}")

        rgb = np.asarray(Image.open(img_path))
        if rgb.shape != (H, W, 3) or rgb.dtype != np.uint8:
            raise AssertionError(f"Invalid RGB shape/dtype {rgb.shape}/{rgb.dtype} for {img_path}")

        mask = np.asarray(Image.open(mask_path))
        if mask.shape != (H, W) or mask.dtype != np.uint8:
            raise AssertionError(f"Invalid mask shape/dtype {mask.shape}/{mask.dtype} for {mask_path}")
        unique_vals = set(np.unique(mask).tolist())
        if not unique_vals.issubset({0, 255}):
            raise AssertionError(f"Non-binary mask values {unique_vals} in {mask_path}")

        fg = mask == 255
        cov = float(np.mean(fg))
        if cov < min_mask_coverage or cov >= 0.995:
            raise AssertionError(
                f"Mask coverage {cov:.4f} out of valid range [{min_mask_coverage}, 0.995) for {mask_path}"
            )
        coverages.append(cov)

        depth = np.load(depth_path)
        if depth.shape != (H, W) or depth.dtype != np.float32:
            raise AssertionError(f"Invalid depth shape/dtype {depth.shape}/{depth.dtype} for {depth_path}")
        if not np.all(np.isfinite(depth)):
            raise AssertionError(f"Non-finite depth values in {depth_path}")
        if np.any(depth[~fg] != 0.0):
            raise AssertionError(f"Non-zero background depth in {depth_path}")
        fg_depths = depth[fg]
        if fg_depths.size == 0 or np.any(fg_depths <= 0.0):
            raise AssertionError(f"Non-positive foreground depth in {depth_path}")

        r_cam = float(frame["radius_m"])
        expected_lo = max(1e-4, r_cam - 0.65 * bbox_diag)
        expected_hi = r_cam + 0.65 * bbox_diag
        d_lo = float(fg_depths.min())
        d_hi = float(fg_depths.max())
        if d_lo < expected_lo or d_hi > expected_hi:
            raise AssertionError(
                f"Depth range [{d_lo:.4f}, {d_hi:.4f}] m outside physical bounds "
                f"[{expected_lo:.4f}, {expected_hi:.4f}] m for {depth_path}"
            )
        d_mins.append(d_lo)
        d_maxs.append(d_hi)

        # Verify orthonormal OpenGL transform_matrix and OpenCV consistency
        c2w_gl = np.asarray(frame["transform_matrix"], dtype=np.float64)
        c2w_cv = np.asarray(frame["c2w_opencv"], dtype=np.float64)
        if not np.allclose(c2w_gl[:3, :3].T @ c2w_gl[:3, :3], np.eye(3), atol=1e-5):
            raise AssertionError("Non-orthonormal transform_matrix rotation")
        if abs(np.linalg.det(c2w_gl[:3, :3]) - 1.0) > 1e-5:
            raise AssertionError("transform_matrix rotation determinant != +1")
        if not np.allclose(opencv_c2w_to_opengl_c2w(c2w_cv), c2w_gl, atol=1e-6):
            raise AssertionError("OpenCV <-> OpenGL transform_matrix mismatch")

    return {
        "object_id": cad_obj.object_id,
        "rig_name": tf["rig_name"],
        "num_views": len(frames),
        "resolution": [W, H],
        "mask_coverage_min": float(min(coverages)),
        "mask_coverage_max": float(max(coverages)),
        "depth_min_m": float(min(d_mins)),
        "depth_max_m": float(max(d_maxs)),
    }


def run_self_test(
    image_size: int = 128,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run end-to-end self-test across all 3 Track B categories and both backends."""
    gen = TrackBCADGenerator(image_width=image_size, image_height=image_size)
    # Pick 1 representative object from each of the 3 Track B categories
    sample_ids = [
        gen.list_object_ids("hollow_shell")[0],
        gen.list_object_ids("thin_elongated_tool")[0],
        gen.list_object_ids("multi_material_assembly")[0],
    ]

    cfg = RenderConfig(
        image_width=image_size,
        image_height=image_size,
        save_depth_npy=True,
        save_depth_png=True,
    )

    report: Dict[str, Any] = {"tested_objects": [], "blender_script_verified": False}

    with tempfile.TemporaryDirectory(prefix="physcert3d_trackb_render_test_") as tmp:
        tmp_root = Path(tmp)
        for oid in sample_ids:
            cad_obj = gen.build_object(oid)
            summaries = render_track_b_object(
                cad_obj=cad_obj,
                output_dir=tmp_root,
                rigs=(30, 12),
                config=cfg,
            )
            obj_checks: Dict[str, Any] = {"object_id": oid, "category": cad_obj.category, "rigs": {}}
            for rig_name, expected_n in (("hemisphere_30", 30), ("hemisphere_12", 12)):
                check = verify_rendered_rig(
                    cad_obj=cad_obj,
                    rig_dir=summaries[rig_name].output_dir,
                    expected_num_views=expected_n,
                )
                obj_checks["rigs"][rig_name] = check
                if verbose:
                    print(
                        f"[PASS] {oid} ({cad_obj.category}) | {rig_name}: "
                        f"mask_cov=[{check['mask_coverage_min']:.3f}, {check['mask_coverage_max']:.3f}], "
                        f"depth=[{check['depth_min_m']:.4f}, {check['depth_max_m']:.4f}] m"
                    )
            report["tested_objects"].append(obj_checks)

        # Verify headless Blender CLI script generator (Cycles + EEVEE syntax & spec)
        sample_obj = gen.build_object(sample_ids[-1])
        for engine in ("CYCLES", "EEVEE"):
            script_path = export_blender_render_script(
                cad_obj=sample_obj,
                output_dir=tmp_root / f"blender_{engine.lower()}",
                rigs=(30, 12),
                blender_config=BlenderRenderConfig(engine=engine, samples=32),
            )
            src = script_path.read_text(encoding="utf-8")
            ast.parse(src)  # Must be syntactically valid Python 3
            spec_file = script_path.parent / "blender_scene_spec.json"
            if not spec_file.exists():
                raise AssertionError(f"Missing blender_scene_spec.json at {spec_file}")
            spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
            if len(spec_data["rigs"]) != 2:
                raise AssertionError("Expected 2 rigs (30 & 12) in Blender scene spec")
            if verbose:
                print(f"[PASS] Blender {engine} script generated & AST-verified -> {script_path.name}")

        report["blender_script_verified"] = True

    return report


# =============================================================================
# CLI Entrypoint
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render 30-view & 12-view RGB, exact depth, masks, and transforms.json for Track B CAD objects."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in verification test across all 3 Track B categories and both backends.",
    )
    parser.add_argument(
        "--object-id",
        type=str,
        default=None,
        help="Specific Track B object_id to render (omit to render all 45 objects).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./track_b_renders"),
        help="Destination root directory for rendered views and transforms.json.",
    )
    parser.add_argument(
        "--rigs",
        nargs="+",
        type=int,
        choices=(30, 12),
        default=[30, 12],
        help="Camera rigs to render (default: 30 12).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Square image resolution (width = height, default: 512).",
    )
    parser.add_argument(
        "--backend",
        choices=("software", "blender-script", "blender-run"),
        default="software",
        help="Rendering backend: pure-NumPy software rasterizer or headless Blender CLI.",
    )
    parser.add_argument(
        "--blender-engine",
        choices=("CYCLES", "EEVEE"),
        default="CYCLES",
        help="Blender render engine when using blender-script or blender-run.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test(image_size=min(args.size, 128), verbose=True)
        return 0

    gen = TrackBCADGenerator(image_width=args.size, image_height=args.size)
    object_ids = [args.object_id] if args.object_id else gen.list_object_ids()

    for oid in object_ids:
        cad_obj = gen.build_object(oid)
        if args.backend == "software":
            summaries = render_track_b_object(
                cad_obj=cad_obj,
                output_dir=args.output_dir,
                rigs=args.rigs,
                config=RenderConfig(image_width=args.size, image_height=args.size),
            )
            for rig_name, s in summaries.items():
                print(
                    f"Rendered {oid}/{rig_name} ({s.num_views} views @ {s.image_width}x{s.image_height}) "
                    f"mask_cov=[{s.min_mask_coverage:.3f}, {s.max_mask_coverage:.3f}] "
                    f"depth=[{s.global_depth_min_m:.4f}, {s.global_depth_max_m:.4f}]m -> {s.output_dir}"
                )
        elif args.backend == "blender-script":
            sp = export_blender_render_script(
                cad_obj=cad_obj,
                output_dir=args.output_dir,
                rigs=args.rigs,
                blender_config=BlenderRenderConfig(
                    engine=args.blender_engine,
                    image_width=args.size,
                    image_height=args.size,
                ),
            )
            print(f"Exported Blender {args.blender_engine} script -> {sp}")
        else:
            sp = render_with_blender(
                cad_obj=cad_obj,
                output_dir=args.output_dir,
                rigs=args.rigs,
                blender_config=BlenderRenderConfig(
                    engine=args.blender_engine,
                    image_width=args.size,
                    image_height=args.size,
                ),
            )
            print(f"Completed Blender {args.blender_engine} render via {sp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
