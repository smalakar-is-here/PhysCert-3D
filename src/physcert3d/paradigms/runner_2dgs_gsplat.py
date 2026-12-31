"""Unified, zero-custom-CUDA-compile 2DGS runner powered by prebuilt ``gsplat``.

Implements the PhysCert3D 2D Gaussian Splatting (surfel) reconstruction paradigm
without any custom CUDA/C++ extension compilation (no ``nvcc``, no
``diff-surfel-rasterization``, no ``simple-knn``). Instead, it uses prebuilt
PyPI ``gsplat`` wheels (``gsplat.rasterization_2dgs``) and enforces four
PhysCert3D invariants:

1. **Train-only foreground mask supervision & sparse-view (6/12-view) stability**:
   Foreground silhouette supervision is strictly restricted to ``split == "train"``
   views (raising on any ``val``/``test`` leakage), paired with opacity-entropy
   binarization and hard surfel scale/anisotropy clamping.
2. **Scale-adaptive TSDF voxel sizing**:
   Computes ``voxel_size <= d_min / 20`` from the object's caliper minimum
   thickness ``d_min`` and caps ``sdf_trunc <= 0.45 * d_min`` to prevent
   thin-tool front/back truncation bias.
3. **Automatic multi-mode watertight closure export**:
   Exports oriented surfels and TSDF geometry through all closure modes
   (``SPR``, ``SPR+VisibilityCarving``, ``GWN+Dipole``, ``AlphaWrap``) via
   ``physcert3d.geometry.closure_and_fsvr`` (including exact ``compute_fsvr``
   and ``verify_topological_manifold`` verification).
4. **GPU wall-time & peak VRAM telemetry + CPU dry-run/mock mode**:
   Logs per-stage and total wall-clock latency and CUDA peak VRAM allocation to
   ``telemetry.json``, and provides a full-pipeline CPU dry-run/mock mode for
   deterministic unit testing without a GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import importlib
import inspect
import json
import logging
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLOSURE_MODES: tuple[str, ...] = (
    "SPR",
    "SPR+VisibilityCarving",
    "GWN+Dipole",
    "AlphaWrap",
)

CLOSURE_MODE_SLUGS: dict[str, str] = {
    "SPR": "spr",
    "SPR+VisibilityCarving": "spr_visibility_carving",
    "GWN+Dipole": "gwn_dipole",
    "AlphaWrap": "alpha_wrap",
}

DEFAULT_MIN_VOXELS_PER_D_MIN: float = 20.0
DEFAULT_THIN_WALL_TRUNC_FRACTION: float = 0.45
SPARSE_VIEW_THRESHOLD: int = 12


# ---------------------------------------------------------------------------
# Configuration & Data Models
# ---------------------------------------------------------------------------


@dataclass
class ViewSample:
    """Single calibrated camera view for 2DGS optimization or evaluation.

    Attributes:
        view_id: Unique identifier for the view.
        split: Dataset partition. Foreground mask supervision is strictly
            restricted to ``"train"`` views.
        K: ``(3, 3)`` pinhole camera intrinsics matrix.
        w2c: ``(4, 4)`` world-to-camera rigid transform matrix.
        width: Image width in pixels.
        height: Image height in pixels.
        image: Optional ``(H, W, 3)`` float32 RGB image in ``[0, 1]``.
        mask: Optional ``(H, W)`` float32 foreground silhouette mask in ``[0, 1]``.
        image_path: Optional path to load ``image`` lazily.
        mask_path: Optional path to load ``mask`` lazily.
    """

    view_id: str
    split: Literal["train", "val", "test"] = "train"
    K: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    w2c: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    width: int = 256
    height: int = 256
    image: np.ndarray | None = None
    mask: np.ndarray | None = None
    image_path: Path | None = None
    mask_path: Path | None = None

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float32)
        self.w2c = np.asarray(self.w2c, dtype=np.float32)
        if self.K.shape != (3, 3):
            raise ValueError(f"View '{self.view_id}': K must have shape (3, 3), got {self.K.shape}")
        if self.w2c.shape != (4, 4):
            raise ValueError(f"View '{self.view_id}': w2c must have shape (4, 4), got {self.w2c.shape}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"View '{self.view_id}': width/height must be positive, got ({self.width}, {self.height})"
            )
        if self.split not in ("train", "val", "test"):
            raise ValueError(f"View '{self.view_id}': invalid split '{self.split}'")
        if self.image is not None:
            self.image = np.asarray(self.image, dtype=np.float32)
        if self.mask is not None:
            self.mask = np.asarray(self.mask, dtype=np.float32)
        if self.image_path is not None:
            self.image_path = Path(self.image_path)
        if self.mask_path is not None:
            self.mask_path = Path(self.mask_path)

    @property
    def c2w(self) -> np.ndarray:
        """Camera-to-world ``(4, 4)`` transform."""
        return np.linalg.inv(self.w2c).astype(np.float32)

    @property
    def camera_center(self) -> np.ndarray:
        """Camera optical center in world coordinates ``(3,)``."""
        return self.c2w[:3, 3]


@dataclass
class SparseViewStabilityConfig:
    """Hyperparameters for train-only mask supervision, entropy, and clamping."""

    lambda_mask_bce: float = 0.25
    lambda_mask_l1: float = 0.15
    lambda_opacity_entropy: float = 0.05
    entropy_warmup_steps: int = 300
    lambda_normal_consistency: float = 0.05
    lambda_depth_distortion: float = 100.0
    lambda_ssim: float = 0.20

    # Surfel scale & anisotropy clamping
    min_surfel_scale: float = 1e-4
    max_surfel_scale_ratio: float = 0.05
    sparse_max_surfel_scale_ratio: float = 0.025
    flat_normal_scale_max: float = 1e-4
    max_anisotropy: float = 6.0
    sparse_max_anisotropy: float = 3.5

    # Sparse-view (6/12-view) adaptation
    sparse_view_threshold: int = SPARSE_VIEW_THRESHOLD
    sparse_lambda_mask_multiplier: float = 2.0
    sparse_lambda_entropy_multiplier: float = 1.5
    opacity_prune_threshold: float = 0.01
    max_surfels_sparse: int = 80_000
    max_surfels_dense: int = 300_000

    def effective_for_view_count(self, n_train_views: int) -> dict[str, float | int | bool]:
        """Resolve effective stability limits for sparse (<=12) vs dense views."""
        is_sparse = n_train_views <= self.sparse_view_threshold
        return {
            "is_sparse_view_mode": is_sparse,
            "lambda_mask_bce": self.lambda_mask_bce
            * (self.sparse_lambda_mask_multiplier if is_sparse else 1.0),
            "lambda_mask_l1": self.lambda_mask_l1
            * (self.sparse_lambda_mask_multiplier if is_sparse else 1.0),
            "lambda_opacity_entropy": self.lambda_opacity_entropy
            * (self.sparse_lambda_entropy_multiplier if is_sparse else 1.0),
            "max_surfel_scale_ratio": (
                self.sparse_max_surfel_scale_ratio if is_sparse else self.max_surfel_scale_ratio
            ),
            "max_anisotropy": self.sparse_max_anisotropy if is_sparse else self.max_anisotropy,
            "max_surfels": self.max_surfels_sparse if is_sparse else self.max_surfels_dense,
        }


@dataclass
class TSDFAdaptiveConfig:
    """Resolved scale-adaptive TSDF fusion parameters derived from ``d_min``."""

    d_min: float
    voxel_size: float
    sdf_trunc: float
    voxels_across_d_min: float
    trunc_voxel_multiplier: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    estimated_grid_dims: tuple[int, int, int]
    estimated_total_voxels: int
    strict_d_min_satisfied: bool
    thin_wall_truncation_safe: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class Runner2DGSConfig:
    """Configuration for the unified 2DGS ``gsplat`` reconstruction runner."""

    object_id: str = "object"
    output_dir: Path = field(default_factory=lambda: Path("outputs/2dgs_gsplat"))

    # Scale-adaptive TSDF sizing (caliper minimum thickness d_min in meters)
    d_min: float = 0.01
    min_voxels_per_d_min: float = DEFAULT_MIN_VOXELS_PER_D_MIN
    trunc_voxel_multiplier: float = 3.0
    min_voxel_size: float = 1e-5
    max_grid_voxels: int | None = None
    allow_memory_relaxation: bool = False

    # Optimization schedule
    num_steps: int = 7_000
    sh_degree: int = 3
    init_num_surfels: int = 10_000
    lr_means: float = 1.6e-4
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_colors: float = 2.5e-3
    near_plane: float = 0.05
    far_plane: float = 10.0
    depth_mode: Literal["median", "expected"] = "median"
    background_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    densify_from_step: int = 500
    densify_until_step: int = 4_000
    densify_interval: int = 200

    # Regularization & sparse-view stability
    stability: SparseViewStabilityConfig = field(default_factory=SparseViewStabilityConfig)

    # Multi-mode closure export
    closure_modes: tuple[str, ...] = CLOSURE_MODES
    closure_grid_resolution: int = 64
    dry_run_closure_grid_resolution: int = 18
    fsvr_max_train_rays: int = 4096
    dry_run_fsvr_max_train_rays: int = 512

    # Runtime & testing controls
    device: str = "cuda"
    dry_run: bool = False
    allow_cpu_fallback: bool = False
    dry_run_steps: int = 25
    dry_run_num_surfels: int = 512
    seed: int = 42
    log_every: int = 250
    save_intermediate_pointcloud: bool = True
    # Patch #9: optional protocol object bbox ((xmin,ymin,zmin),(xmax,ymax,zmax)); when set, surfels outside the
    # bbox padded by 5% of its diagonal (same pad as _estimate_scene_bounds) are excluded from TSDF + closure.
    extraction_bbox: tuple | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.d_min <= 0.0:
            raise ValueError(f"d_min (caliper thickness) must be > 0, got {self.d_min}")
        if self.min_voxels_per_d_min < DEFAULT_MIN_VOXELS_PER_D_MIN:
            raise ValueError(
                f"min_voxels_per_d_min must be >= {DEFAULT_MIN_VOXELS_PER_D_MIN} "
                f"to satisfy voxel_size <= d_min / 20, got {self.min_voxels_per_d_min}"
            )
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}")
        if not self.closure_modes:
            raise ValueError("closure_modes must contain at least one closure mode")
        unknown = [m for m in self.closure_modes if m not in CLOSURE_MODE_SLUGS]
        if unknown:
            raise ValueError(
                f"Unsupported closure modes {unknown}. Valid modes: {list(CLOSURE_MODES)}"
            )


@dataclass
class StageTelemetry:
    """Wall-time and peak VRAM metrics for a single pipeline stage."""

    stage: str
    wall_time_s: float
    peak_vram_mb: float
    peak_vram_reserved_mb: float


@dataclass
class RunTelemetry:
    """End-to-end GPU/CPU timing, memory, and environment telemetry."""

    object_id: str
    device: str
    is_dry_run: bool
    zero_custom_cuda_compile: bool
    gpu_name: str | None
    cuda_version: str | None
    torch_version: str | None
    gsplat_version: str | None
    total_wall_time_s: float
    peak_vram_mb: float
    peak_vram_reserved_mb: float
    stages: list[StageTelemetry]
    timestamp_utc: str
    used_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "device": self.device,
            "is_dry_run": self.is_dry_run,
            "used_fallback": self.used_fallback,
            "zero_custom_cuda_compile": self.zero_custom_cuda_compile,
            "gpu_name": self.gpu_name,
            "cuda_version": self.cuda_version,
            "torch_version": self.torch_version,
            "gsplat_version": self.gsplat_version,
            "total_wall_time_s": round(self.total_wall_time_s, 6),
            "peak_vram_mb": round(self.peak_vram_mb, 3),
            "peak_vram_reserved_mb": round(self.peak_vram_reserved_mb, 3),
            "stages": [
                {
                    "stage": s.stage,
                    "wall_time_s": round(s.wall_time_s, 6),
                    "peak_vram_mb": round(s.peak_vram_mb, 3),
                    "peak_vram_reserved_mb": round(s.peak_vram_reserved_mb, 3),
                }
                for s in self.stages
            ],
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass
class ClosureExportRecord:
    """Result metadata for a single exported closure mode."""

    mode: str
    slug: str
    mesh_path: Path
    backend: str
    is_watertight: bool
    fsvr: float | None
    num_vertices: int
    num_faces: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "slug": self.slug,
            "mesh_path": str(self.mesh_path),
            "backend": self.backend,
            "is_watertight": self.is_watertight,
            "fsvr": self.fsvr,
            "num_vertices": self.num_vertices,
            "num_faces": self.num_faces,
            "metadata": self.metadata,
        }


@dataclass
class Runner2DGSResult:
    """Complete output bundle returned by :class:`Runner2DGSGsplat`."""

    object_id: str
    output_dir: Path
    n_train_views: int
    n_excluded_non_train_views: int
    sparse_view_mode_active: bool
    final_num_surfels: int
    final_losses: dict[str, float]
    tsdf_config: TSDFAdaptiveConfig
    tsdf_mesh_path: Path
    oriented_surfel_ply_path: Path | None
    closure_exports: dict[str, ClosureExportRecord]
    telemetry: RunTelemetry
    telemetry_path: Path
    manifest_path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "output_dir": str(self.output_dir),
            "n_train_views": self.n_train_views,
            "n_excluded_non_train_views": self.n_excluded_non_train_views,
            "sparse_view_mode_active": self.sparse_view_mode_active,
            "final_num_surfels": self.final_num_surfels,
            "final_losses": self.final_losses,
            "tsdf_config": self.tsdf_config.to_dict(),
            "tsdf_mesh_path": str(self.tsdf_mesh_path),
            "oriented_surfel_ply_path": (
                str(self.oriented_surfel_ply_path) if self.oriented_surfel_ply_path else None
            ),
            "closure_exports": {k: v.to_dict() for k, v in self.closure_exports.items()},
            "telemetry": self.telemetry.to_dict(),
            "telemetry_path": str(self.telemetry_path),
            "manifest_path": str(self.manifest_path),
        }


# ---------------------------------------------------------------------------
# Requirement (1): Train-Only Supervision, Entropy & Scale/Anisotropy Clamping
# ---------------------------------------------------------------------------


def validate_train_only_supervision(
    views: Sequence[ViewSample],
    *,
    reject_non_train: bool = False,
) -> tuple[list[ViewSample], int]:
    """Enforce strict ``train``-only supervision hygiene.

    Prevents ``val`` or ``test`` foreground masks or RGB frames from ever
    entering optimization, visibility carving, FSVR, or TSDF fusion.

    Args:
        views: Sequence of camera views.
        reject_non_train: If ``True``, raises ``ValueError`` if any view has
            ``split != "train"``. If ``False``, filters out non-``train`` views
            and returns the count excluded.

    Returns:
        Tuple ``(train_views, n_excluded)``.
    """
    if not views:
        raise ValueError("views must be non-empty")

    non_train = [v for v in views if v.split != "train"]
    if reject_non_train and non_train:
        bad_ids = [f"{v.view_id}({v.split})" for v in non_train]
        raise ValueError(
            f"Train-only supervision violation: received non-train views {bad_ids}"
        )

    train_views = [v for v in views if v.split == "train"]
    if not train_views:
        raise ValueError("No views with split == 'train' were provided")

    return train_views, len(non_train)


def compute_opacity_entropy_loss_np(opacities: np.ndarray, eps: float = 1e-6) -> float:
    """Compute binary Shannon entropy of surfel opacities in NumPy.

    Drives surfel opacities toward ``{0, 1}`` to eliminate semi-transparent
    floaters under sparse 6/12-view supervision.
    """
    o = np.clip(np.asarray(opacities, dtype=np.float64), eps, 1.0 - eps)
    entropy = -(o * np.log(o) + (1.0 - o) * np.log(1.0 - o))
    return float(np.mean(entropy))


def compute_foreground_mask_loss_np(
    rendered_alpha: np.ndarray,
    gt_mask: np.ndarray,
    *,
    lambda_bce: float = 0.25,
    lambda_l1: float = 0.15,
    eps: float = 1e-6,
) -> float:
    """Compute train-only foreground mask supervision loss (BCE + L1) in NumPy."""
    alpha = np.clip(np.asarray(rendered_alpha, dtype=np.float64), eps, 1.0 - eps)
    mask = np.clip(np.asarray(gt_mask, dtype=np.float64), 0.0, 1.0)
    bce = -(mask * np.log(alpha) + (1.0 - mask) * np.log(1.0 - alpha))
    l1 = np.abs(alpha - mask)
    return float(lambda_bce * np.mean(bce) + lambda_l1 * np.mean(l1))


def clamp_surfel_scales_and_anisotropy_np(
    log_scales: np.ndarray,
    *,
    min_scale: float,
    max_scale: float,
    max_anisotropy: float,
    flat_normal_scale_max: float = 1e-4,
) -> np.ndarray:
    """Clamp 2DGS surfel log-scales ``(N, 3)`` for sparse-view stability (NumPy).

    In 2DGS, columns ``0, 1`` are the tangent-plane disk radii ``(s_u, s_v)``
    and column ``2`` is the flat normal thickness ``s_n``.

    Guarantees:
      1. ``min_scale <= s_u, s_v <= max_scale``
      2. ``max(s_u, s_v) / min(s_u, s_v) <= max_anisotropy`` (by shrinking the
         larger tangent axis toward ``max_anisotropy * min_axis`` so surfels
         never inflate across empty space).
      3. ``s_n <= flat_normal_scale_max``.
    """
    arr = np.asarray(log_scales, dtype=np.float64).copy()
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"log_scales must have shape (N, 3), got {arr.shape}")
    if min_scale <= 0.0 or max_scale < min_scale:
        raise ValueError(f"Invalid scale bounds: min={min_scale}, max={max_scale}")
    if max_anisotropy < 1.0:
        raise ValueError(f"max_anisotropy must be >= 1.0, got {max_anisotropy}")

    log_min = math.log(min_scale)
    log_max = math.log(max_scale)
    log_aniso = math.log(max_anisotropy)

    # 1. Clamp tangent scales to [min_scale, max_scale]
    tangent = np.clip(arr[:, :2], log_min, log_max)

    # 2. Enforce anisotropy ratio max(s_u, s_v) / min(s_u, s_v) <= max_anisotropy
    min_tangent = np.minimum(tangent[:, 0], tangent[:, 1])
    cap_tangent = np.minimum(min_tangent + log_aniso, log_max)
    tangent[:, 0] = np.minimum(tangent[:, 0], cap_tangent)
    tangent[:, 1] = np.minimum(tangent[:, 1], cap_tangent)

    # 3. Keep 2D surfel normal thickness flat
    normal_min = math.log(max(min_scale * 0.1, 1e-7))
    normal_max = math.log(max(flat_normal_scale_max, 1e-7))
    normal_log = np.clip(arr[:, 2], normal_min, max(normal_min, normal_max))

    arr[:, :2] = tangent
    arr[:, 2] = normal_log
    return arr.astype(log_scales.dtype, copy=False)


def compute_opacity_entropy_loss_torch(opacities: Any, eps: float = 1e-6) -> Any:
    """Compute binary Shannon entropy of surfel opacities in PyTorch."""
    import torch

    o = torch.clamp(opacities, min=eps, max=1.0 - eps)
    return -(o * torch.log(o) + (1.0 - o) * torch.log(1.0 - o)).mean()


def compute_foreground_mask_loss_torch(
    rendered_alpha: Any,
    gt_mask: Any,
    *,
    lambda_bce: float = 0.25,
    lambda_l1: float = 0.15,
    eps: float = 1e-6,
) -> Any:
    """Compute train-only foreground mask supervision loss (BCE + L1) in PyTorch."""
    import torch
    import torch.nn.functional as F

    alpha = torch.clamp(rendered_alpha, min=eps, max=1.0 - eps)
    mask = torch.clamp(gt_mask, min=0.0, max=1.0)
    bce = F.binary_cross_entropy(alpha, mask)
    l1 = F.l1_loss(alpha, mask)
    return lambda_bce * bce + lambda_l1 * l1


def clamp_surfel_scales_and_anisotropy_torch(
    log_scales: Any,
    *,
    min_scale: float,
    max_scale: float,
    max_anisotropy: float,
    flat_normal_scale_max: float = 1e-4,
) -> None:
    """In-place 2DGS surfel scale & anisotropy clamping for PyTorch tensors."""
    import torch

    if min_scale <= 0.0 or max_scale < min_scale:
        raise ValueError(f"Invalid scale bounds: min={min_scale}, max={max_scale}")
    if max_anisotropy < 1.0:
        raise ValueError(f"max_anisotropy must be >= 1.0, got {max_anisotropy}")

    log_min = math.log(min_scale)
    log_max = math.log(max_scale)
    log_aniso = math.log(max_anisotropy)
    normal_min = math.log(max(min_scale * 0.1, 1e-7))
    normal_max = math.log(max(flat_normal_scale_max, 1e-7))

    with torch.no_grad():
        log_scales[:, :2].clamp_(min=log_min, max=log_max)
        min_tangent = torch.minimum(log_scales[:, 0], log_scales[:, 1])
        cap_tangent = torch.clamp(min_tangent + log_aniso, max=log_max)
        log_scales[:, 0] = torch.minimum(log_scales[:, 0], cap_tangent)
        log_scales[:, 1] = torch.minimum(log_scales[:, 1], cap_tangent)
        log_scales[:, 2].clamp_(min=normal_min, max=max(normal_min, normal_max))


# ---------------------------------------------------------------------------
# Requirement (2): Scale-Adaptive TSDF Voxel Sizing (voxel_size <= d_min / 20)
# ---------------------------------------------------------------------------


def compute_scale_adaptive_tsdf_params(
    d_min: float,
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    *,
    min_voxels_per_d_min: float = DEFAULT_MIN_VOXELS_PER_D_MIN,
    trunc_voxel_multiplier: float = 3.0,
    min_voxel_size: float = 1e-5,
    max_grid_voxels: int | None = None,
    allow_memory_relaxation: bool = False,
) -> TSDFAdaptiveConfig:
    """Compute scale-adaptive TSDF voxel size and thin-wall-safe truncation.

    Guarantees:
      - ``voxel_size <= d_min / 20`` (specifically ``<= d_min / min_voxels_per_d_min``)
        to resolve thin tools/blades/shells without voxel under-sampling.
      - ``sdf_trunc <= min(trunc_voxel_multiplier * voxel_size, 0.45 * d_min)``
        so front and back surfaces of a thin wall of thickness ``d_min`` never
        overlap inside the TSDF truncation band (eliminating thin-tool
        truncation bias).
    """
    if d_min <= 0.0:
        raise ValueError(f"d_min must be strictly positive, got {d_min}")
    if min_voxels_per_d_min < DEFAULT_MIN_VOXELS_PER_D_MIN:
        raise ValueError(
            f"min_voxels_per_d_min must be >= {DEFAULT_MIN_VOXELS_PER_D_MIN}, "
            f"got {min_voxels_per_d_min}"
        )

    bmin = np.asarray(bbox_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(bbox_max, dtype=np.float64).reshape(3)
    extents = np.maximum(bmax - bmin, d_min)

    upper_bound = d_min / float(min_voxels_per_d_min)
    voxel_size = min(upper_bound, max(min_voxel_size, upper_bound))
    if voxel_size > upper_bound:
        voxel_size = upper_bound

    dims = tuple(int(max(1, math.ceil(float(e) / voxel_size))) for e in extents)
    total_voxels = dims[0] * dims[1] * dims[2]

    if max_grid_voxels is not None and total_voxels > max_grid_voxels and allow_memory_relaxation:
        scale_factor = (total_voxels / float(max_grid_voxels)) ** (1.0 / 3.0)
        voxel_size = voxel_size * scale_factor
        dims = tuple(int(max(1, math.ceil(float(e) / voxel_size))) for e in extents)
        total_voxels = dims[0] * dims[1] * dims[2]
        logger.warning(
            "Relaxed TSDF voxel_size to %.6f m due to max_grid_voxels=%d "
            "(d_min/20=%.6f m; strict_d_min_satisfied=False)",
            voxel_size,
            max_grid_voxels,
            d_min / DEFAULT_MIN_VOXELS_PER_D_MIN,
        )

    max_safe_trunc = DEFAULT_THIN_WALL_TRUNC_FRACTION * d_min
    sdf_trunc = min(trunc_voxel_multiplier * voxel_size, max_safe_trunc)
    if sdf_trunc < 1.5 * voxel_size and 1.5 * voxel_size <= max_safe_trunc:
        sdf_trunc = 1.5 * voxel_size

    voxels_across = d_min / voxel_size
    strict_ok = voxel_size <= (d_min / DEFAULT_MIN_VOXELS_PER_D_MIN) * (1.0 + 1e-12)
    trunc_safe = sdf_trunc <= max_safe_trunc * (1.0 + 1e-12)

    return TSDFAdaptiveConfig(
        d_min=float(d_min),
        voxel_size=float(voxel_size),
        sdf_trunc=float(sdf_trunc),
        voxels_across_d_min=float(voxels_across),
        trunc_voxel_multiplier=float(sdf_trunc / voxel_size),
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        estimated_grid_dims=dims,
        estimated_total_voxels=int(total_voxels),
        strict_d_min_satisfied=bool(strict_ok),
        thin_wall_truncation_safe=bool(trunc_safe),
    )


# ---------------------------------------------------------------------------
# Requirement (4): GPU Wall-Time & Peak VRAM Telemetry Tracker
# ---------------------------------------------------------------------------


class GPUTelemetryTracker:
    """Tracks per-stage and total wall-time and peak CUDA VRAM usage."""

    def __init__(self, object_id: str, device: str, is_dry_run: bool) -> None:
        self.object_id = object_id
        self.device = device
        self.is_dry_run = is_dry_run
        self._stages: list[StageTelemetry] = []
        self._run_start: float = time.perf_counter()
        self._global_peak_vram_mb: float = 0.0
        self._global_peak_reserved_mb: float = 0.0
        self._torch = self._try_import_torch()
        self._use_cuda = (
            not is_dry_run
            and device.startswith("cuda")
            and self._torch is not None
            and bool(self._torch.cuda.is_available())
        )
        if self._use_cuda:
            self._torch.cuda.synchronize()
            self._torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def _try_import_torch() -> Any | None:
        try:
            import torch

            return torch
        except ImportError:
            return None

    @staticmethod
    def _try_gsplat_version() -> str | None:
        try:
            import gsplat

            return str(getattr(gsplat, "__version__", "installed"))
        except ImportError:
            return None

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure wall-time and peak VRAM for a named pipeline stage."""
        if self._use_cuda:
            self._torch.cuda.synchronize()
            self._torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self._use_cuda:
                self._torch.cuda.synchronize()
                peak_alloc = float(self._torch.cuda.max_memory_allocated()) / (1024.0**2)
                peak_res = float(self._torch.cuda.max_memory_reserved()) / (1024.0**2)
            else:
                peak_alloc = 0.0
                peak_res = 0.0
            elapsed = time.perf_counter() - t0
            self._global_peak_vram_mb = max(self._global_peak_vram_mb, peak_alloc)
            self._global_peak_reserved_mb = max(self._global_peak_reserved_mb, peak_res)
            self._stages.append(
                StageTelemetry(
                    stage=name,
                    wall_time_s=elapsed,
                    peak_vram_mb=peak_alloc,
                    peak_vram_reserved_mb=peak_res,
                )
            )
            logger.info(
                "[2DGS Telemetry] stage=%s wall_time=%.3fs peak_vram=%.1fMB reserved=%.1fMB",
                name,
                elapsed,
                peak_alloc,
                peak_res,
            )

    def finalize(self) -> RunTelemetry:
        """Build final :class:`RunTelemetry` summary."""
        total_wall = time.perf_counter() - self._run_start
        gpu_name: str | None = None
        cuda_version: str | None = None
        torch_version: str | None = None
        if self._torch is not None:
            torch_version = str(getattr(self._torch, "__version__", None))
            cuda_version = getattr(self._torch.version, "cuda", None)
            if self._use_cuda:
                gpu_name = str(self._torch.cuda.get_device_name(0))

        return RunTelemetry(
            object_id=self.object_id,
            device=self.device if not self.is_dry_run else "cpu (dry-run mock)",
            is_dry_run=self.is_dry_run,
            zero_custom_cuda_compile=True,
            gpu_name=gpu_name,
            cuda_version=cuda_version,
            torch_version=torch_version,
            gsplat_version=self._try_gsplat_version(),
            total_wall_time_s=total_wall,
            peak_vram_mb=self._global_peak_vram_mb,
            peak_vram_reserved_mb=self._global_peak_reserved_mb,
            stages=list(self._stages),
            timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            used_fallback=bool(self.is_dry_run),
        )


# ---------------------------------------------------------------------------
# Lightweight Mesh / Oriented Point-Cloud I/O (Zero External Dependencies)
# ---------------------------------------------------------------------------


def write_oriented_pointcloud_ply(
    path: Path,
    points: np.ndarray,
    normals: np.ndarray,
    opacities: np.ndarray | None = None,
) -> Path:
    """Write an oriented surfel point cloud as an ASCII PLY file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    nrms = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    n_pts = pts.shape[0]
    if nrms.shape[0] != n_pts:
        raise ValueError(f"points ({n_pts}) and normals ({nrms.shape[0]}) length mismatch")

    has_opacity = opacities is not None
    opa = (
        np.asarray(opacities, dtype=np.float32).reshape(-1)
        if has_opacity
        else np.ones(n_pts, dtype=np.float32)
    )

    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {n_pts}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
    ]
    if has_opacity:
        header.append("property float opacity")
    header.append("end_header")

    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n")
        for i in range(n_pts):
            if has_opacity:
                f.write(
                    f"{pts[i, 0]:.6f} {pts[i, 1]:.6f} {pts[i, 2]:.6f} "
                    f"{nrms[i, 0]:.6f} {nrms[i, 1]:.6f} {nrms[i, 2]:.6f} "
                    f"{opa[i]:.6f}\n"
                )
            else:
                f.write(
                    f"{pts[i, 0]:.6f} {pts[i, 1]:.6f} {pts[i, 2]:.6f} "
                    f"{nrms[i, 0]:.6f} {nrms[i, 1]:.6f} {nrms[i, 2]:.6f}\n"
                )
    return path


def write_triangle_mesh_ply(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
) -> Path:
    """Write a triangulated mesh as an ASCII PLY file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    has_normals = normals is not None
    nrms = np.asarray(normals, dtype=np.float32).reshape(-1, 3) if has_normals else None

    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {verts.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_normals:
        header.extend(["property float nx", "property float ny", "property float nz"])
    header.extend(
        [
            f"element face {tris.shape[0]}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
    )

    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n")
        for i in range(verts.shape[0]):
            if has_normals and nrms is not None:
                f.write(
                    f"{verts[i, 0]:.6f} {verts[i, 1]:.6f} {verts[i, 2]:.6f} "
                    f"{nrms[i, 0]:.6f} {nrms[i, 1]:.6f} {nrms[i, 2]:.6f}\n"
                )
            else:
                f.write(f"{verts[i, 0]:.6f} {verts[i, 1]:.6f} {verts[i, 2]:.6f}\n")
        for j in range(tris.shape[0]):
            f.write(f"3 {tris[j, 0]} {tris[j, 1]} {tris[j, 2]}\n")
    return path


def _make_watertight_box_mesh(
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Create a closed, outward-oriented 8-vertex, 12-triangle box mesh."""
    x0, y0, z0 = (float(v) for v in bbox_min)
    x1, y1, z1 = (float(v) for v in bbox_max)
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return verts, faces


def _load_image_and_mask(view: ViewSample) -> tuple[np.ndarray, np.ndarray | None]:
    """Load RGB image ``(H, W, 3)`` and optional foreground mask ``(H, W)``."""
    rgb = view.image
    if rgb is None and view.image_path is not None and view.image_path.exists():
        from PIL import Image

        with Image.open(view.image_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    if rgb is None:
        rgb = np.full((view.height, view.width, 3), 0.5, dtype=np.float32)

    mask = view.mask
    if mask is None and view.mask_path is not None and view.mask_path.exists():
        from PIL import Image

        with Image.open(view.mask_path) as im:
            m = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            mask = (m >= 0.5).astype(np.float32)
    if mask is not None and mask.ndim == 3:
        mask = mask[..., 0]

    return rgb, mask


def _quats_to_normals_np(quats: np.ndarray) -> np.ndarray:
    """Convert unit quaternions ``(N, 4)`` ``(w, x, y, z)`` to surfel normals.

    In 2DGS, the local surfel normal is the third column ``R[:, 2]`` of the
    rotation matrix induced by the surfel quaternion.
    """
    q = np.asarray(quats, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    nx = 2.0 * (x * z + w * y)
    ny = 2.0 * (y * z - w * x)
    nz = 1.0 - 2.0 * (x * x + y * y)
    n = np.stack([nx, ny, nz], axis=-1)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    return n.astype(np.float32)


def _estimate_scene_bounds(
    points: np.ndarray | None,
    train_views: Sequence[ViewSample],
    d_min: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate object bounding box ``(bbox_min, bbox_max, scene_extent)``."""
    if points is not None and points.shape[0] >= 4:
        pts = np.asarray(points, dtype=np.float64)
        pmin = np.percentile(pts, 1.0, axis=0)
        pmax = np.percentile(pts, 99.0, axis=0)
        pad = max(2.0 * d_min, 0.05 * float(np.linalg.norm(pmax - pmin)))
        bmin = pmin - pad
        bmax = pmax + pad
        extent = float(np.linalg.norm(bmax - bmin))
        return bmin, bmax, max(extent, 20.0 * d_min)

    centers = np.stack([v.camera_center for v in train_views], axis=0).astype(np.float64)
    mean_c = np.mean(centers, axis=0)
    radius = float(np.mean(np.linalg.norm(centers - mean_c, axis=1)))
    half = max(0.35 * radius, 10.0 * d_min)
    bmin = np.array([-half, -half, -half], dtype=np.float64)
    bmax = np.array([half, half, half], dtype=np.float64)
    return bmin, bmax, float(np.linalg.norm(bmax - bmin))


def _orient_normals_toward_train_cameras(
    points: np.ndarray,
    normals: np.ndarray,
    train_views: Sequence[ViewSample],
) -> np.ndarray:
    """Orient surfel normals consistently outward using train-camera visibility voting."""
    if len(points) == 0 or not train_views:
        return normals.astype(np.float32, copy=False)
    pts = np.asarray(points, dtype=np.float64)
    nrms = np.asarray(normals, dtype=np.float64).copy()
    cams = np.stack([v.camera_center.astype(np.float64) for v in train_views], axis=0)  # (C, 3)

    # Vote across nearest k cameras (up to 5) so concave cavity walls face their observing cameras
    k_cams = min(5, len(cams))
    chunk = 4096
    for start in range(0, len(pts), chunk):
        p_c = pts[start : start + chunk]  # (B, 3)
        n_c = nrms[start : start + chunk]  # (B, 3)
        diff = cams[None, :, :] - p_c[:, None, :]  # (B, C, 3)
        d2 = np.sum(diff * diff, axis=2)  # (B, C)
        nearest_idx = np.argpartition(d2, kth=k_cams - 1, axis=1)[:, :k_cams]
        rows_b = np.arange(len(p_c))[:, None]
        v_dirs = diff[rows_b, nearest_idx]  # (B, k, 3)
        v_dirs /= np.maximum(np.linalg.norm(v_dirs, axis=2, keepdims=True), 1e-8)
        mean_dot = np.mean(np.einsum("bki,bi->bk", v_dirs, n_c), axis=1)
        flip = mean_dot < 0.0
        nrms[start : start + chunk][flip] *= -1.0

    return nrms.astype(np.float32)


def extract_train_free_space_rays(
    train_views: Sequence[ViewSample],
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    *,
    max_rays: int = 4096,
    seed: int = 42,
    rendered_depths: Mapping[str, np.ndarray] | None = None,
    depth_margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample observed free-space rays strictly from ``train`` views.

    Combines:
      1. Stratified background rays (``mask < 0.5``) extending past the object bbox.
      2. Foreground free-space segments (``mask >= 0.5``) truncated at
         ``rendered_depth - depth_margin`` when rendered 2DGS median depths are
         available, enabling detection and carving of interior concavity domes
         (e.g., cups and bowls).

    Note: ``depth_margin`` defaults to ``0.0`` because downstream functions
    (``close_mesh_spr_visibility_carved()`` and ``compute_fsvr()``) already
    apply the safety margin once; subtracting a non-zero margin here as well
    would conservatively double-subtract on foreground free-space rays.

    Uses the standardized OpenCV half-pixel center convention
    ``((u + 0.5) - cx) / fx, ((v + 0.5) - cy) / fy``.
    """
    bad_splits = [f"{v.view_id}({v.split})" for v in train_views if v.split != "train"]
    if bad_splits:
        raise ValueError(
            f"Train-only invariant violated in extract_train_free_space_rays: {bad_splits}"
        )

    rng = np.random.default_rng(seed)
    bmin = np.asarray(bbox_min, dtype=np.float64)
    bmax = np.asarray(bbox_max, dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))

    per_view_quota = max(2, max_rays // max(1, len(train_views)))
    origins_list: list[np.ndarray] = []
    dirs_list: list[np.ndarray] = []
    depths_list: list[np.ndarray] = []

    for view in train_views:
        _, mask = _load_image_and_mask(view)
        if mask is None:
            continue

        fx, fy = float(view.K[0, 0]), float(view.K[1, 1])
        cx, cy = float(view.K[0, 2]), float(view.K[1, 2])
        c2w = view.c2w.astype(np.float64)
        R = c2w[:3, :3]
        cam_o = c2w[:3, 3]
        dist_to_center = float(np.linalg.norm(center - cam_o))

        depth_map = rendered_depths.get(view.view_id) if rendered_depths is not None else None
        has_fg_depth = depth_map is not None and depth_map.shape == mask.shape

        bg_quota = per_view_quota // 2 if has_fg_depth else per_view_quota
        fg_quota = per_view_quota - bg_quota if has_fg_depth else 0

        # (a) Stratified background rays (mask < 0.5)
        ys_bg, xs_bg = np.where(mask < 0.5)
        if ys_bg.size > 0 and bg_quota > 0:
            if ys_bg.size > bg_quota:
                idx = rng.choice(ys_bg.size, size=bg_quota, replace=False)
                ys_bg = ys_bg[idx]
                xs_bg = xs_bg[idx]
            dirs_cam = np.stack(
                [
                    (xs_bg.astype(np.float64) + 0.5 - cx) / max(fx, 1e-8),
                    (ys_bg.astype(np.float64) + 0.5 - cy) / max(fy, 1e-8),
                    np.ones_like(xs_bg, dtype=np.float64),
                ],
                axis=-1,
            )
            dirs_w = (R @ dirs_cam.T).T
            dirs_w /= np.maximum(np.linalg.norm(dirs_w, axis=-1, keepdims=True), 1e-8)
            free_d = np.full((dirs_w.shape[0],), dist_to_center + 0.75 * diag, dtype=np.float64)
            origins_list.append(np.broadcast_to(cam_o, dirs_w.shape).copy())
            dirs_list.append(dirs_w)
            depths_list.append(free_d)

        # (b) Foreground free-space rays truncated at rendered depth - depth_margin
        if has_fg_depth and fg_quota > 0 and depth_map is not None:
            valid_fg = (mask >= 0.5) & np.isfinite(depth_map) & (depth_map > depth_margin + 1e-4)
            ys_fg, xs_fg = np.where(valid_fg)
            if ys_fg.size > 0:
                if ys_fg.size > fg_quota:
                    idx = rng.choice(ys_fg.size, size=fg_quota, replace=False)
                    ys_fg = ys_fg[idx]
                    xs_fg = xs_fg[idx]
                dirs_cam = np.stack(
                    [
                        (xs_fg.astype(np.float64) + 0.5 - cx) / max(fx, 1e-8),
                        (ys_fg.astype(np.float64) + 0.5 - cy) / max(fy, 1e-8),
                        np.ones_like(xs_fg, dtype=np.float64),
                    ],
                    axis=-1,
                )
                # Convert z-depth to Euclidean ray distance along unit direction
                ray_cos = 1.0 / np.maximum(np.linalg.norm(dirs_cam, axis=-1), 1e-8)
                dirs_w = (R @ dirs_cam.T).T
                dirs_w /= np.maximum(np.linalg.norm(dirs_w, axis=-1, keepdims=True), 1e-8)
                z_d = depth_map[ys_fg, xs_fg].astype(np.float64)
                euclid_d = z_d / np.maximum(ray_cos, 1e-6)
                free_d_fg = np.maximum(0.0, euclid_d - float(depth_margin))
                origins_list.append(np.broadcast_to(cam_o, dirs_w.shape).copy())
                dirs_list.append(dirs_w)
                depths_list.append(free_d_fg)

    if not origins_list:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )

    return (
        np.concatenate(origins_list, axis=0),
        np.concatenate(dirs_list, axis=0),
        np.concatenate(depths_list, axis=0),
    )


def extract_train_empty_rays(
    train_views: Sequence[ViewSample],
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    *,
    max_rays: int = 4096,
    seed: int = 42,
    rendered_depths: Mapping[str, np.ndarray] | None = None,
    depth_margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backwards-compatible alias for :func:`extract_train_free_space_rays`."""
    return extract_train_free_space_rays(
        train_views,
        bbox_min,
        bbox_max,
        max_rays=max_rays,
        seed=seed,
        rendered_depths=rendered_depths,
        depth_margin=depth_margin,
    )


# ---------------------------------------------------------------------------
# Requirement (3): Automatic Export to All Closure Modes via closure_and_fsvr
# ---------------------------------------------------------------------------


def _resolve_closure_module() -> Any | None:
    """Lazily import ``physcert3d.geometry.closure_and_fsvr`` if available."""
    try:
        return importlib.import_module("physcert3d.geometry.closure_and_fsvr")
    except ImportError:
        return None


def _run_physcert_closure_and_fsvr(
    module: Any,
    *,
    mode: str,
    points: np.ndarray,
    normals: np.ndarray,
    train_rays_o: np.ndarray,
    train_rays_d: np.ndarray,
    train_free_depth: np.ndarray,
    d_min: float,
    resolution: int,
    mesh_path: Path,
    spr_depth: int = 8,
    camera_positions: np.ndarray | None = None,
    is_dry_run: bool = False,
) -> ClosureExportRecord:
    """Invoke exact functions in ``physcert3d.geometry.closure_and_fsvr``."""
    pts64 = np.asarray(points, dtype=np.float64)
    nrms64 = np.asarray(normals, dtype=np.float64)
    slug = CLOSURE_MODE_SLUGS[mode]
    train_splits = ["train"] * int(train_rays_o.shape[0])

    if mode == "SPR":
        cres = module.close_mesh_spr(
            vertices=pts64,
            faces=None,
            normals=nrms64,
            depth=int(spr_depth),
            resolution=resolution,
            camera_positions=camera_positions,
        )
    elif mode == "SPR+VisibilityCarving":
        cres = module.close_mesh_spr_visibility_carved(
            vertices=pts64,
            faces=None,
            train_rays_o=train_rays_o,
            train_rays_d=train_rays_d,
            train_free_depth=train_free_depth,
            normals=nrms64,
            depth=int(spr_depth),
            resolution=resolution,
            depth_margin=max(0.002, 0.25 * d_min),
            camera_positions=camera_positions,
            ray_splits=train_splits,
        )
    elif mode == "GWN+Dipole":
        cres = module.close_mesh_gwn_dipole(
            vertices=pts64,
            faces=None,
            normals=nrms64,
            resolution=resolution,
            camera_positions=camera_positions,
        )
    elif mode == "AlphaWrap":
        cres = module.close_mesh_alpha_wrap(
            vertices=pts64,
            faces=None,
            alpha=max(1.5 * d_min, 0.005),
            offset=max(0.25 * d_min, 0.001),
            resolution=resolution,
        )
    else:
        raise ValueError(f"Unsupported closure mode '{mode}'")

    verts = np.asarray(cres.vertices, dtype=np.float32)
    faces = np.asarray(cres.faces, dtype=np.int32)
    write_triangle_mesh_ply(mesh_path, verts, faces)

    # Exact Free-Space Violation Rate (FSVR) on train-only free-space rays
    fsvr_val: float | None = None
    fsvr_dict: dict[str, Any] = {}
    if train_rays_o.shape[0] > 0 and faces.shape[0] > 0 and hasattr(module, "compute_fsvr"):
        fsvr_res = module.compute_fsvr(
            vertices=verts.astype(np.float64),
            faces=faces,
            train_rays_o=train_rays_o,
            train_rays_d=train_rays_d,
            train_free_depth=train_free_depth,
            compute_ray_pierced=True,
            ray_splits=train_splits,
            allowed_splits=("train",),
            ray_set_role="train_carving",
        )
        fsvr_val = float(fsvr_res.fsvr)
        fsvr_dict = fsvr_res.to_dict()

    # Topological manifold verification (including self-intersections & single-component check)
    is_watertight = True
    manifold_dict: dict[str, Any] = {}
    if faces.shape[0] > 0 and hasattr(module, "verify_topological_manifold"):
        check_si = (not is_dry_run) or (faces.shape[0] <= 10_000)
        mrep = module.verify_topological_manifold(
            vertices=verts.astype(np.float64),
            faces=faces,
            check_self_intersections=check_si,
            max_self_intersection_pairs=100,
        )
        is_watertight = bool(mrep.is_watertight)
        manifold_dict = {
            "is_watertight": bool(mrep.is_watertight),
            "is_manifold": bool(mrep.is_manifold),
            "is_certified_solid": bool(mrep.is_certified_solid),
            "num_components": int(mrep.num_components),
            "num_non_manifold_vertices": int(mrep.num_non_manifold_vertices),
            "has_self_intersections": bool(mrep.has_self_intersections),
            "euler_characteristic": int(mrep.euler_characteristic),
            "genus": mrep.genus,
            "num_boundary_edges": int(mrep.num_boundary_edges),
        }

    return ClosureExportRecord(
        mode=mode,
        slug=slug,
        mesh_path=mesh_path,
        backend=f"closure_and_fsvr:{cres.backend}",
        is_watertight=is_watertight,
        fsvr=fsvr_val,
        num_vertices=int(verts.shape[0]),
        num_faces=int(faces.shape[0]),
        metadata={
            "method": cres.method,
            "used_fallback": bool(cres.used_fallback),
            "fsvr_metrics": fsvr_dict,
            "manifold": manifold_dict,
            "closure_metadata": dict(cres.metadata),
        },
    )


def export_all_closure_modes(
    *,
    closure_modes: Sequence[str],
    points: np.ndarray,
    normals: np.ndarray,
    tsdf_mesh_path: Path,
    train_views: Sequence[ViewSample],
    d_min: float,
    tsdf_config: TSDFAdaptiveConfig,
    output_dir: Path,
    is_dry_run: bool = False,
    closure_grid_resolution: int = 64,
    fsvr_max_train_rays: int = 4096,
    seed: int = 42,
    closure_fn: Callable[..., Mapping[str, Any]] | None = None,
    rendered_depths: Mapping[str, np.ndarray] | None = None,
) -> dict[str, ClosureExportRecord]:
    """Export reconstruction to all requested closure modes via ``closure_and_fsvr.py``.

    Supports ``SPR``, ``SPR+VisibilityCarving``, ``GWN+Dipole``, and ``AlphaWrap``.
    Uses ``physcert3d.geometry.closure_and_fsvr`` (both on GPU and in CPU dry-run
    mode, since ``closure_and_fsvr`` provides pure-NumPy/SciPy fallbacks) unless
    a custom ``closure_fn`` is injected or the module is unavailable.
    """
    closures_root = output_dir / "closures"
    closures_root.mkdir(parents=True, exist_ok=True)
    closure_mod = None if closure_fn is not None else _resolve_closure_module()

    train_rays_o, train_rays_d, train_free_depth = extract_train_free_space_rays(
        train_views,
        tsdf_config.bbox_min,
        tsdf_config.bbox_max,
        max_rays=fsvr_max_train_rays,
        seed=seed,
        rendered_depths=rendered_depths,
        depth_margin=0.0,  # Downstream close_mesh_spr_visibility_carved / compute_fsvr apply margin once
    )
    cam_positions = (
        np.stack([v.camera_center.astype(np.float64) for v in train_views], axis=0)
        if train_views
        else None
    )
    bbox_extent = float(
        np.linalg.norm(
            np.asarray(tsdf_config.bbox_max, dtype=np.float64)
            - np.asarray(tsdf_config.bbox_min, dtype=np.float64)
        )
    )
    spr_depth = (
        6
        if is_dry_run
        else int(np.clip(math.ceil(math.log2(max(bbox_extent / max(d_min / 20.0, 1e-5), 2.0))), 8, 10))
    )

    records: dict[str, ClosureExportRecord] = {}
    fallback_verts, fallback_faces = _make_watertight_box_mesh(
        tsdf_config.bbox_min, tsdf_config.bbox_max
    )

    for mode in closure_modes:
        slug = CLOSURE_MODE_SLUGS[mode]
        mode_dir = closures_root / slug
        mode_dir.mkdir(parents=True, exist_ok=True)
        mesh_path = mode_dir / "mesh.ply"

        if closure_fn is not None:
            raw_out = dict(
                closure_fn(
                    mode=mode,
                    points=points,
                    normals=normals,
                    tsdf_mesh_path=tsdf_mesh_path,
                    train_views=train_views,
                    train_rays_o=train_rays_o,
                    train_rays_d=train_rays_d,
                    train_free_depth=train_free_depth,
                    d_min=d_min,
                    voxel_size=tsdf_config.voxel_size,
                    output_dir=mode_dir,
                )
            )
            out_mesh = Path(raw_out.get("mesh_path", mesh_path))
            if not out_mesh.exists():
                write_triangle_mesh_ply(out_mesh, fallback_verts, fallback_faces)
            records[mode] = ClosureExportRecord(
                mode=mode,
                slug=slug,
                mesh_path=out_mesh,
                backend="injected_closure_fn",
                is_watertight=bool(raw_out.get("is_watertight", True)),
                fsvr=(
                    float(raw_out["fsvr"])
                    if raw_out.get("fsvr") is not None
                    else None
                ),
                num_vertices=int(raw_out.get("num_vertices", fallback_verts.shape[0])),
                num_faces=int(raw_out.get("num_faces", fallback_faces.shape[0])),
                metadata={
                    k: v
                    for k, v in raw_out.items()
                    if k
                    not in {
                        "mesh_path",
                        "is_watertight",
                        "fsvr",
                        "num_vertices",
                        "num_faces",
                    }
                },
            )
            continue

        if closure_mod is not None and hasattr(closure_mod, "close_mesh_spr"):
            records[mode] = _run_physcert_closure_and_fsvr(
                closure_mod,
                mode=mode,
                points=points,
                normals=normals,
                train_rays_o=train_rays_o,
                train_rays_d=train_rays_d,
                train_free_depth=train_free_depth,
                d_min=d_min,
                resolution=closure_grid_resolution,
                mesh_path=mesh_path,
                spr_depth=spr_depth,
                camera_positions=cam_positions,
                is_dry_run=is_dry_run,
            )
            continue

        if not is_dry_run:
            raise RuntimeError(
                "physcert3d.geometry.closure_and_fsvr is required when dry_run=False "
                "(refusing to emit mock FSVR or bounding-box meshes)."
            )

        # Standalone dry-run fallback only if closure_and_fsvr.py is not importable
        write_triangle_mesh_ply(mesh_path, fallback_verts, fallback_faces)
        mock_fsvr_by_mode = {
            "SPR": 0.045,
            "SPR+VisibilityCarving": 0.012,
            "GWN+Dipole": 0.018,
            "AlphaWrap": 0.025,
        }
        records[mode] = ClosureExportRecord(
            mode=mode,
            slug=slug,
            mesh_path=mesh_path,
            backend="dry_run_mock" if is_dry_run else "fallback_stub",
            is_watertight=True,
            fsvr=mock_fsvr_by_mode.get(mode, 0.02),
            num_vertices=int(fallback_verts.shape[0]),
            num_faces=int(fallback_faces.shape[0]),
            metadata={
                "voxel_size": tsdf_config.voxel_size,
                "d_min": d_min,
                "n_input_surfels": int(points.shape[0]),
                "n_train_views_carving": len(train_views),
            },
        )

    manifest_path = closures_root / "closure_manifest.json"
    manifest_path.write_text(
        json.dumps({k: v.to_dict() for k, v in records.items()}, indent=2),
        encoding="utf-8",
    )
    return records


# ---------------------------------------------------------------------------
# Unified 2DGS gsplat Runner
# ---------------------------------------------------------------------------


class Runner2DGSGsplat:
    """Unified, zero-custom-CUDA-compile 2DGS runner using prebuilt ``gsplat``.

    Usage::

        cfg = Runner2DGSConfig(
            object_id="caliper_01",
            output_dir=Path("outputs/caliper_01"),
            d_min=0.004,  # 4 mm thin blade -> voxel_size <= 0.2 mm
            dry_run=True, # CPU dry-run for unit testing without GPU
        )
        runner = Runner2DGSGsplat(cfg)
        result = runner.run(views)
    """

    def __init__(
        self,
        config: Runner2DGSConfig,
        *,
        closure_fn: Callable[..., Mapping[str, Any]] | None = None,
    ) -> None:
        self.config = config
        self._closure_fn = closure_fn
        self._last_rendered_depths: dict[str, np.ndarray] = {}

    def _should_use_dry_run(self) -> bool:
        """Determine whether to execute the CPU dry-run/mock backend."""
        if self.config.dry_run:
            return True
        if not self.config.device.startswith("cuda"):
            if self.config.allow_cpu_fallback:
                logger.warning(
                    "Non-CUDA device '%s' requested with allow_cpu_fallback=True; using CPU dry-run mode.",
                    self.config.device,
                )
                return True
            raise RuntimeError(
                f"Non-dry-run 2DGS requires a CUDA device, got device='{self.config.device}'. "
                "Set dry_run=True or allow_cpu_fallback=True for CPU unit testing."
            )

        try:
            import torch
            import gsplat  # noqa: F401
        except ImportError as exc:
            if self.config.allow_cpu_fallback:
                logger.warning(
                    "GPU dependencies unavailable (%s); falling back to CPU dry-run mode.",
                    exc,
                )
                return True
            raise RuntimeError(
                "Prebuilt 'torch' and 'gsplat' packages are required for GPU mode "
                "(zero custom CUDA compile). Install prebuilt wheels or set "
                "dry_run=True / allow_cpu_fallback=True for CPU testing."
            ) from exc

        if not torch.cuda.is_available():
            if self.config.allow_cpu_fallback:
                logger.warning(
                    "CUDA device not available; falling back to CPU dry-run mode."
                )
                return True
            raise RuntimeError(
                "CUDA is not available on this host. Set dry_run=True or "
                "allow_cpu_fallback=True for CPU unit testing."
            )
        return False

    def run(
        self,
        views: Sequence[ViewSample],
        *,
        init_points: np.ndarray | None = None,
        reject_non_train: bool = False,
    ) -> Runner2DGSResult:
        """Execute full 2DGS reconstruction, adaptive TSDF fusion, and closures.

        Args:
            views: Input views. Only ``split == "train"`` views are ever used
                for RGB/mask supervision, TSDF fusion, visibility carving, and FSVR.
            init_points: Optional ``(M, 3)`` initial SfM / visual-hull points.
            reject_non_train: If ``True``, raises ``ValueError`` if any view in
                ``views`` has ``split != "train"``.

        Returns:
            :class:`Runner2DGSResult` with mesh paths, closure records, and
            GPU/CPU telemetry.
        """
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        # Strict split hygiene: guarantee train-only foreground mask supervision
        train_views, n_excluded = validate_train_only_supervision(
            views, reject_non_train=reject_non_train
        )
        eff_stability = cfg.stability.effective_for_view_count(len(train_views))
        is_dry_run = self._should_use_dry_run()

        tracker = GPUTelemetryTracker(
            object_id=cfg.object_id,
            device=cfg.device,
            is_dry_run=is_dry_run,
        )

        with tracker.stage("init"):
            bbox_min, bbox_max, scene_extent = _estimate_scene_bounds(
                init_points, train_views, cfg.d_min
            )
            tsdf_cfg = compute_scale_adaptive_tsdf_params(
                d_min=cfg.d_min,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                min_voxels_per_d_min=cfg.min_voxels_per_d_min,
                trunc_voxel_multiplier=cfg.trunc_voxel_multiplier,
                min_voxel_size=cfg.min_voxel_size,
                max_grid_voxels=cfg.max_grid_voxels,
                allow_memory_relaxation=cfg.allow_memory_relaxation,
            )

        with tracker.stage("train"):
            if is_dry_run:
                surfel_state, final_losses = self._run_cpu_dry_run_mock(
                    train_views=train_views,
                    init_points=init_points,
                    bbox_min=bbox_min,
                    bbox_max=bbox_max,
                    scene_extent=scene_extent,
                    eff_stability=eff_stability,
                )
            else:
                surfel_state, final_losses = self._run_gsplat_2dgs_gpu(
                    train_views=train_views,
                    init_points=init_points,
                    bbox_min=bbox_min,
                    bbox_max=bbox_max,
                    scene_extent=scene_extent,
                    eff_stability=eff_stability,
                )

        if cfg.extraction_bbox is not None and not is_dry_run:
            _eb_min = np.asarray(cfg.extraction_bbox[0], dtype=np.float64)
            _eb_max = np.asarray(cfg.extraction_bbox[1], dtype=np.float64)
            _pad = 0.05 * float(np.linalg.norm(_eb_max - _eb_min))
            _m = surfel_state["means"]
            _inside = np.all((_m >= _eb_min - _pad) & (_m <= _eb_max + _pad), axis=1)
            logger.info("[PATCH9] extraction bbox keeps %d / %d surfels", int(_inside.sum()), int(_m.shape[0]))
            print(f"[PATCH9] extraction bbox keeps {int(_inside.sum())} / {int(_m.shape[0])} surfels", flush=True)
            if int(_inside.sum()) >= 16:
                surfel_state = {k: (v[_inside] if hasattr(v, 'shape') and getattr(v, 'shape', (0,))[0] == _m.shape[0] else v)
                                for k, v in surfel_state.items()}

        with tracker.stage("tsdf_extraction"):
            pts = surfel_state["means"]
            nrms = surfel_state["normals"]
            opas = surfel_state["opacities"]

            surfel_bmin, surfel_bmax, _ = _estimate_scene_bounds(
                pts, train_views, cfg.d_min
            )
            tsdf_cfg = compute_scale_adaptive_tsdf_params(
                d_min=cfg.d_min,
                bbox_min=surfel_bmin,
                bbox_max=surfel_bmax,
                min_voxels_per_d_min=cfg.min_voxels_per_d_min,
                trunc_voxel_multiplier=cfg.trunc_voxel_multiplier,
                min_voxel_size=cfg.min_voxel_size,
                max_grid_voxels=cfg.max_grid_voxels,
                allow_memory_relaxation=cfg.allow_memory_relaxation,
            )

            oriented_ply_path: Path | None = None
            if cfg.save_intermediate_pointcloud:
                oriented_ply_path = write_oriented_pointcloud_ply(
                    cfg.output_dir / "oriented_surfels.ply",
                    pts,
                    nrms,
                    opas,
                )

            tsdf_mesh_path = self._extract_adaptive_tsdf_mesh(
                surfel_state=surfel_state,
                train_views=train_views,
                tsdf_cfg=tsdf_cfg,
                is_dry_run=is_dry_run,
            )

        with tracker.stage("closure_export"):
            if is_dry_run:
                closure_res = cfg.dry_run_closure_grid_resolution
                max_rays_eff = cfg.dry_run_fsvr_max_train_rays
            else:
                surfel_extent = float(
                    np.linalg.norm(
                        np.asarray(tsdf_cfg.bbox_max, dtype=np.float64)
                        - np.asarray(tsdf_cfg.bbox_min, dtype=np.float64)
                    )
                )
                adaptive_res = int(math.ceil(surfel_extent / max(cfg.d_min / 4.0, 1e-4)))
                closure_res = max(cfg.closure_grid_resolution, min(128, adaptive_res))
                max_rays_eff = cfg.fsvr_max_train_rays
            closure_exports = export_all_closure_modes(
                closure_modes=cfg.closure_modes,
                points=pts,
                normals=nrms,
                tsdf_mesh_path=tsdf_mesh_path,
                train_views=train_views,
                d_min=cfg.d_min,
                tsdf_config=tsdf_cfg,
                output_dir=cfg.output_dir,
                is_dry_run=is_dry_run,
                closure_grid_resolution=closure_res,
                fsvr_max_train_rays=max_rays_eff,
                seed=cfg.seed,
                closure_fn=self._closure_fn,
                rendered_depths=self._last_rendered_depths or None,
            )

        telemetry = tracker.finalize()
        telemetry_path = cfg.output_dir / "telemetry.json"
        telemetry_path.write_text(
            json.dumps(telemetry.to_dict(), indent=2),
            encoding="utf-8",
        )

        manifest_path = cfg.output_dir / "run_manifest.json"
        result = Runner2DGSResult(
            object_id=cfg.object_id,
            output_dir=cfg.output_dir,
            n_train_views=len(train_views),
            n_excluded_non_train_views=n_excluded,
            sparse_view_mode_active=bool(eff_stability["is_sparse_view_mode"]),
            final_num_surfels=int(pts.shape[0]),
            final_losses=final_losses,
            tsdf_config=tsdf_cfg,
            tsdf_mesh_path=tsdf_mesh_path,
            oriented_surfel_ply_path=oriented_ply_path,
            closure_exports=closure_exports,
            telemetry=telemetry,
            telemetry_path=telemetry_path,
            manifest_path=manifest_path,
        )
        manifest_path.write_text(
            json.dumps(result.to_dict(), indent=2),
            encoding="utf-8",
        )
        return result

    # -----------------------------------------------------------------------
    # GPU Backend: Zero-Custom-CUDA-Compile Prebuilt gsplat (2DGS Surfel Mode)
    # -----------------------------------------------------------------------

    def _run_gsplat_2dgs_gpu(
        self,
        *,
        train_views: Sequence[ViewSample],
        init_points: np.ndarray | None,
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
        scene_extent: float,
        eff_stability: Mapping[str, float | int | bool],
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Run differentiable 2DGS surfel optimization using prebuilt ``gsplat``."""
        import torch
        import torch.nn.functional as F
        import gsplat

        rasterize_2dgs = getattr(gsplat, "rasterization_2dgs", None)
        if rasterize_2dgs is None:
            from gsplat.rendering import rasterization_2dgs as rasterize_2dgs  # type: ignore

        if rasterize_2dgs is None:
            raise RuntimeError(
                "Installed 'gsplat' does not expose 'rasterization_2dgs'. "
                "Please install prebuilt gsplat >= 1.4.0."
            )

        cfg = self.config
        device = torch.device(cfg.device)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        assert all(v.split == "train" for v in train_views), (
            "Internal invariant violated: non-train view reached GPU training loop"
        )

        cached_views: list[dict[str, Any]] = []
        for v in train_views:
            rgb_np, mask_np = _load_image_and_mask(v)
            cached_views.append(
                {
                    "view_id": v.view_id,
                    "split": v.split,
                    "w2c": torch.tensor(v.w2c, dtype=torch.float32, device=device).unsqueeze(0),
                    "K": torch.tensor(v.K, dtype=torch.float32, device=device).unsqueeze(0),
                    "width": int(v.width),
                    "height": int(v.height),
                    "rgb": torch.tensor(rgb_np, dtype=torch.float32, device=device),
                    "mask": (
                        torch.tensor(mask_np, dtype=torch.float32, device=device)
                        if mask_np is not None
                        else None
                    ),
                }
            )

        rng = np.random.default_rng(cfg.seed)
        if init_points is not None and init_points.shape[0] > 0:
            pts_np = np.asarray(init_points, dtype=np.float32)
            n_surfels = pts_np.shape[0]
        else:
            n_surfels = min(cfg.init_num_surfels, int(eff_stability["max_surfels"]))
            pts_np = rng.uniform(bbox_min, bbox_max, size=(n_surfels, 3)).astype(np.float32)

        max_scale = float(eff_stability["max_surfel_scale_ratio"]) * scene_extent
        min_scale = cfg.stability.min_surfel_scale
        max_aniso = float(eff_stability["max_anisotropy"])
        init_scale = max(min_scale * 2.0, min(0.01 * scene_extent, max_scale * 0.5))

        log_scales_np = np.full((n_surfels, 3), math.log(init_scale), dtype=np.float32)
        log_scales_np[:, 2] = math.log(cfg.stability.flat_normal_scale_max * 0.5)

        quats_np = rng.normal(size=(n_surfels, 4)).astype(np.float32)
        quats_np /= np.maximum(np.linalg.norm(quats_np, axis=-1, keepdims=True), 1e-8)

        sh_dim = (cfg.sh_degree + 1) ** 2
        sh_np = np.zeros((n_surfels, sh_dim, 3), dtype=np.float32)

        means = torch.nn.Parameter(torch.tensor(pts_np, dtype=torch.float32, device=device))
        log_scales = torch.nn.Parameter(
            torch.tensor(log_scales_np, dtype=torch.float32, device=device)
        )
        quats = torch.nn.Parameter(torch.tensor(quats_np, dtype=torch.float32, device=device))
        logit_opacities = torch.nn.Parameter(
            torch.full((n_surfels,), -0.85, dtype=torch.float32, device=device)
        )
        sh_coeffs = torch.nn.Parameter(torch.tensor(sh_np, dtype=torch.float32, device=device))

        optimizer = torch.optim.Adam(
            [
                {"params": [means], "lr": cfg.lr_means},
                {"params": [log_scales], "lr": cfg.lr_scales},
                {"params": [quats], "lr": cfg.lr_quats},
                {"params": [logit_opacities], "lr": cfg.lr_opacities},
                {"params": [sh_coeffs], "lr": cfg.lr_colors},
            ]
        )

        rast_sig = inspect.signature(rasterize_2dgs)
        supports_distloss = "distloss" in rast_sig.parameters
        supports_depth_mode = "depth_mode" in rast_sig.parameters

        def _compute_ssim_loss(img_pred: Any, img_gt: Any) -> Any:
            # Pure-PyTorch windowed SSIM (11x11 box kernel) without custom CUDA
            x = img_pred.permute(2, 0, 1).unsqueeze(0)
            y = img_gt.permute(2, 0, 1).unsqueeze(0)
            c1 = 0.01 ** 2
            c2 = 0.03 ** 2
            mu_x = F.avg_pool2d(x, kernel_size=11, stride=1, padding=5)
            mu_y = F.avg_pool2d(y, kernel_size=11, stride=1, padding=5)
            sigma_x = F.avg_pool2d(x * x, kernel_size=11, stride=1, padding=5) - mu_x * mu_x
            sigma_y = F.avg_pool2d(y * y, kernel_size=11, stride=1, padding=5) - mu_y * mu_y
            sigma_xy = F.avg_pool2d(x * y, kernel_size=11, stride=1, padding=5) - mu_x * mu_y
            ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
                (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
            )
            return 1.0 - ssim_map.mean()

        def _make_optimizer(m_p: Any, ls_p: Any, q_p: Any, lo_p: Any, sh_p: Any) -> Any:
            return torch.optim.Adam(
                [
                    {"params": [m_p], "lr": cfg.lr_means},
                    {"params": [ls_p], "lr": cfg.lr_scales},
                    {"params": [q_p], "lr": cfg.lr_quats},
                    {"params": [lo_p], "lr": cfg.lr_opacities},
                    {"params": [sh_p], "lr": cfg.lr_colors},
                ]
            )

        bg_tensor = torch.tensor(cfg.background_color, dtype=torch.float32, device=device)
        n_views = len(cached_views)
        max_surfels_cap = int(eff_stability["max_surfels"])
        grad_accum = torch.zeros(means.shape[0], dtype=torch.float32, device=device)
        grad_count = torch.zeros(means.shape[0], dtype=torch.float32, device=device)
        view_order = rng.permutation(n_views)
        last_losses: dict[str, float] = {}

        for step in range(1, cfg.num_steps + 1):
            epoch_idx = (step - 1) % n_views
            if epoch_idx == 0:
                view_order = rng.permutation(n_views)
            view = cached_views[int(view_order[epoch_idx])]
            optimizer.zero_grad(set_to_none=True)

            scales = torch.exp(log_scales)
            opacities = torch.sigmoid(logit_opacities)
            unit_quats = F.normalize(quats, dim=-1)

            rast_kwargs: dict[str, Any] = {
                "means": means,
                "quats": unit_quats,
                "scales": scales,
                "opacities": opacities,
                "colors": sh_coeffs,
                "viewmats": view["w2c"],
                "Ks": view["K"],
                "width": view["width"],
                "height": view["height"],
                "near_plane": cfg.near_plane,
                "far_plane": cfg.far_plane,
                "sh_degree": cfg.sh_degree,
                "render_mode": "RGB+ED",
                "packed": False,
            }
            if supports_distloss:
                rast_kwargs["distloss"] = True
            if supports_depth_mode:
                rast_kwargs["depth_mode"] = cfg.depth_mode

            out = rasterize_2dgs(**rast_kwargs)
            render_colors = out[0]
            render_alphas = out[1]
            render_normals = out[2] if len(out) > 2 else None
            render_normals_from_depth = out[3] if len(out) > 3 else None
            render_distort = out[4] if len(out) > 4 else None

            rgb_pred = render_colors[0, ..., :3]
            alpha_pred = render_alphas[0, ..., 0]
            rgb_comp = rgb_pred + (1.0 - alpha_pred.unsqueeze(-1)) * bg_tensor

            l_l1 = F.l1_loss(rgb_comp, view["rgb"])
            if cfg.stability.lambda_ssim > 0.0 and min(view["height"], view["width"]) >= 11:
                l_dssim = _compute_ssim_loss(rgb_comp, view["rgb"])
                l_rgb = (1.0 - cfg.stability.lambda_ssim) * l_l1 + cfg.stability.lambda_ssim * l_dssim
            else:
                l_rgb = l_l1

            # (1a) Train-only foreground mask supervision
            if view["mask"] is not None:
                l_mask = compute_foreground_mask_loss_torch(
                    alpha_pred,
                    view["mask"],
                    lambda_bce=float(eff_stability["lambda_mask_bce"]),
                    lambda_l1=float(eff_stability["lambda_mask_l1"]),
                )
            else:
                l_mask = torch.zeros((), device=device)

            # (1b) Opacity-entropy binarization (with warmup)
            entropy_weight = (
                float(eff_stability["lambda_opacity_entropy"])
                if step >= cfg.stability.entropy_warmup_steps
                else float(eff_stability["lambda_opacity_entropy"])
                * (step / max(1, cfg.stability.entropy_warmup_steps))
            )
            l_entropy = entropy_weight * compute_opacity_entropy_loss_torch(opacities)

            # (1c) 2DGS normal consistency & depth distortion regularization
            if render_normals is not None and render_normals_from_depth is not None:
                n_r = F.normalize(render_normals[0], dim=-1)
                n_d = F.normalize(render_normals_from_depth[0], dim=-1)
                l_normal = cfg.stability.lambda_normal_consistency * (
                    1.0 - (n_r * n_d).sum(dim=-1)
                ).mean()
            else:
                l_normal = torch.zeros((), device=device)

            if render_distort is not None:
                l_dist = cfg.stability.lambda_depth_distortion * render_distort.mean()
            else:
                l_dist = torch.zeros((), device=device)

            loss = l_rgb + l_mask + l_entropy + l_normal + l_dist
            loss.backward()
            optimizer.step()

            # (1d) Hard surfel scale & anisotropy clamping + unit quaternion projection
            clamp_surfel_scales_and_anisotropy_torch(
                log_scales,
                min_scale=min_scale,
                max_scale=max_scale,
                max_anisotropy=max_aniso,
                flat_normal_scale_max=cfg.stability.flat_normal_scale_max,
            )
            with torch.no_grad():
                quats.copy_(F.normalize(quats, dim=-1))
                if means.grad is not None and grad_accum.shape[0] == means.shape[0]:
                    g_norm = torch.linalg.norm(means.grad, dim=-1)
                    grad_accum += g_norm
                    grad_count += (g_norm > 0).float()

                # Adaptive densification (clone/split) + opacity pruning
                if (
                    cfg.densify_from_step <= step <= cfg.densify_until_step
                    and cfg.densify_interval > 0
                    and step % cfg.densify_interval == 0
                ):
                    avg_grad = grad_accum / torch.clamp(grad_count, min=1.0)
                    cur_opas = torch.sigmoid(logit_opacities)
                    cur_scales = torch.exp(log_scales[:, :2]).max(dim=-1).values
                    keep_mask = cur_opas >= cfg.stability.opacity_prune_threshold
                    if int(keep_mask.sum().item()) < 64:
                        keep_mask = torch.ones_like(keep_mask, dtype=torch.bool)

                    high_grad = (avg_grad >= 2e-4) & keep_mask
                    split_mask = high_grad & (cur_scales > 0.01 * scene_extent)
                    clone_mask = high_grad & ~split_mask

                    base_m = means[keep_mask].detach()
                    base_ls = log_scales[keep_mask].detach()
                    base_q = quats[keep_mask].detach()
                    base_lo = logit_opacities[keep_mask].detach()
                    base_sh = sh_coeffs[keep_mask].detach()

                    add_m, add_ls, add_q, add_lo, add_sh = [], [], [], [], []
                    room = max(0, max_surfels_cap - int(base_m.shape[0]))
                    if room > 0 and bool(clone_mask.any()):
                        idx_c = torch.nonzero(clone_mask, as_tuple=False).squeeze(-1)[:room]
                        add_m.append(means[idx_c].detach())
                        add_ls.append(log_scales[idx_c].detach())
                        add_q.append(quats[idx_c].detach())
                        add_lo.append(logit_opacities[idx_c].detach())
                        add_sh.append(sh_coeffs[idx_c].detach())
                        room -= int(idx_c.shape[0])
                    if room > 0 and bool(split_mask.any()):
                        idx_s = torch.nonzero(split_mask, as_tuple=False).squeeze(-1)[:room]
                        jitter = torch.randn_like(means[idx_s]) * torch.exp(log_scales[idx_s]).clamp(max=max_scale)
                        add_m.append((means[idx_s] + jitter).detach())
                        ls_split = log_scales[idx_s].detach().clone()
                        ls_split[:, :2] -= math.log(1.6)
                        add_ls.append(ls_split)
                        add_q.append(quats[idx_s].detach())
                        add_lo.append(logit_opacities[idx_s].detach())
                        add_sh.append(sh_coeffs[idx_s].detach())

                    new_m = torch.cat([base_m, *add_m], dim=0) if add_m else base_m
                    new_ls = torch.cat([base_ls, *add_ls], dim=0) if add_ls else base_ls
                    new_q = torch.cat([base_q, *add_q], dim=0) if add_q else base_q
                    new_lo = torch.cat([base_lo, *add_lo], dim=0) if add_lo else base_lo
                    new_sh = torch.cat([base_sh, *add_sh], dim=0) if add_sh else base_sh

                    means = torch.nn.Parameter(new_m)
                    log_scales = torch.nn.Parameter(new_ls)
                    quats = torch.nn.Parameter(new_q)
                    logit_opacities = torch.nn.Parameter(new_lo)
                    sh_coeffs = torch.nn.Parameter(new_sh)
                    optimizer = _make_optimizer(means, log_scales, quats, logit_opacities, sh_coeffs)
                    grad_accum = torch.zeros(means.shape[0], dtype=torch.float32, device=device)
                    grad_count = torch.zeros(means.shape[0], dtype=torch.float32, device=device)

            if step % cfg.log_every == 0 or step == cfg.num_steps:
                last_losses = {
                    "total": float(loss.item()),
                    "rgb": float(l_rgb.item()),
                    "mask_train_only": float(l_mask.item()),
                    "opacity_entropy": float(l_entropy.item()),
                    "normal_consistency": float(l_normal.item()),
                    "depth_distortion": float(l_dist.item()),
                }
                logger.info(
                    "[2DGS GPU] step=%d/%d total=%.4f rgb=%.4f mask=%.4f ent=%.4f",
                    step,
                    cfg.num_steps,
                    last_losses["total"],
                    last_losses["rgb"],
                    last_losses["mask_train_only"],
                    last_losses["opacity_entropy"],
                )

        with torch.no_grad():
            final_opacities = torch.sigmoid(logit_opacities)
            keep = final_opacities >= cfg.stability.opacity_prune_threshold
            if int(keep.sum().item()) < 16:
                keep = torch.ones_like(keep, dtype=torch.bool)
            means_np = means[keep].detach().cpu().numpy().astype(np.float32)
            quats_out = F.normalize(quats[keep], dim=-1).detach().cpu().numpy().astype(np.float32)
            scales_out = torch.exp(log_scales[keep]).detach().cpu().numpy().astype(np.float32)
            opacities_out = final_opacities[keep].detach().cpu().numpy().astype(np.float32)
            sh_out = sh_coeffs[keep].detach().cpu().numpy().astype(np.float32)

        normals_np = _orient_normals_toward_train_cameras(
            means_np, _quats_to_normals_np(quats_out), train_views
        )
        surfel_state = {
            "means": means_np,
            "normals": normals_np,
            "quats": quats_out,
            "scales": scales_out,
            "opacities": opacities_out,
            "sh_coeffs": sh_out,
        }
        return surfel_state, last_losses

    # -----------------------------------------------------------------------
    # CPU Dry-Run / Mock Backend (Unit-Testable Without GPU)
    # -----------------------------------------------------------------------

    def _run_cpu_dry_run_mock(
        self,
        *,
        train_views: Sequence[ViewSample],
        init_points: np.ndarray | None,
        bbox_min: np.ndarray,
        bbox_max: np.ndarray,
        scene_extent: float,
        eff_stability: Mapping[str, float | int | bool],
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Deterministic CPU dry-run exercising real clamping, entropy & mask math."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        assert all(v.split == "train" for v in train_views), (
            "Internal invariant violated: non-train view reached dry-run loop"
        )

        if init_points is not None and init_points.shape[0] > 0:
            means = np.asarray(init_points, dtype=np.float32).copy()
            n_surfels = means.shape[0]
        else:
            n_surfels = cfg.dry_run_num_surfels
            center = 0.5 * (bbox_min + bbox_max)
            half = 0.5 * (bbox_max - bbox_min)
            half_shell = np.maximum(half * 0.5, 0.5 * cfg.d_min)
            dirs = rng.normal(size=(n_surfels, 3))
            dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-8)
            means = (center + dirs * half_shell).astype(np.float32)

        max_scale = float(eff_stability["max_surfel_scale_ratio"]) * scene_extent
        min_scale = cfg.stability.min_surfel_scale
        max_aniso = float(eff_stability["max_anisotropy"])

        log_scales = rng.uniform(
            math.log(min_scale * 0.5),
            math.log(max_scale * 2.5),
            size=(n_surfels, 3),
        ).astype(np.float32)

        quats = rng.normal(size=(n_surfels, 4)).astype(np.float32)
        quats /= np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
        logit_opacities = rng.normal(loc=0.2, scale=0.8, size=(n_surfels,)).astype(np.float32)

        n_steps = min(cfg.num_steps, cfg.dry_run_steps)
        last_losses: dict[str, float] = {}

        for step in range(1, n_steps + 1):
            view = train_views[(step - 1) % len(train_views)]
            _, gt_mask = _load_image_and_mask(view)

            opacities = 1.0 / (1.0 + np.exp(-logit_opacities))

            eps = 1e-6
            o_clip = np.clip(opacities, eps, 1.0 - eps)
            l_entropy = float(eff_stability["lambda_opacity_entropy"]) * compute_opacity_entropy_loss_np(
                o_clip
            )
            d_entropy_d_logit = -(o_clip * (1.0 - o_clip) * np.log(o_clip / (1.0 - o_clip)))
            logit_opacities = logit_opacities - 0.15 * float(
                eff_stability["lambda_opacity_entropy"]
            ) * d_entropy_d_logit.astype(np.float32)

            if gt_mask is not None:
                alpha_proxy = np.clip(
                    gt_mask * float(np.mean(opacities)) + 0.05 * (1.0 - gt_mask),
                    eps,
                    1.0 - eps,
                )
                l_mask = compute_foreground_mask_loss_np(
                    alpha_proxy,
                    gt_mask,
                    lambda_bce=float(eff_stability["lambda_mask_bce"]),
                    lambda_l1=float(eff_stability["lambda_mask_l1"]),
                )
            else:
                l_mask = 0.0

            log_scales = clamp_surfel_scales_and_anisotropy_np(
                log_scales,
                min_scale=min_scale,
                max_scale=max_scale,
                max_anisotropy=max_aniso,
                flat_normal_scale_max=cfg.stability.flat_normal_scale_max,
            )

            l_rgb = float(0.15 * math.exp(-step / max(1.0, float(n_steps))))
            last_losses = {
                "total": l_rgb + l_mask + l_entropy,
                "rgb": l_rgb,
                "mask_train_only": l_mask,
                "opacity_entropy": l_entropy,
                "normal_consistency": 0.01,
                "depth_distortion": 0.005,
            }

        final_opacities = (1.0 / (1.0 + np.exp(-logit_opacities))).astype(np.float32)
        keep = final_opacities >= cfg.stability.opacity_prune_threshold
        if int(np.sum(keep)) < 16:
            keep = np.ones(n_surfels, dtype=bool)

        means_out = means[keep]
        center_out = np.mean(means_out, axis=0, keepdims=True)
        normals_out = means_out - center_out
        normals_out /= np.maximum(np.linalg.norm(normals_out, axis=-1, keepdims=True), 1e-8)

        surfel_state = {
            "means": means_out.astype(np.float32),
            "normals": normals_out.astype(np.float32),
            "quats": quats[keep].astype(np.float32),
            "scales": np.exp(log_scales[keep]).astype(np.float32),
            "opacities": final_opacities[keep].astype(np.float32),
        }
        return surfel_state, last_losses

    # -----------------------------------------------------------------------
    # Scale-Adaptive TSDF Extraction (Open3D ScalableTSDFVolume + CPU Fallback)
    # -----------------------------------------------------------------------

    def _extract_adaptive_tsdf_mesh(
        self,
        *,
        surfel_state: Mapping[str, np.ndarray],
        train_views: Sequence[ViewSample],
        tsdf_cfg: TSDFAdaptiveConfig,
        is_dry_run: bool,
    ) -> Path:
        """Fuse rendered median depths into a scale-adaptive TSDF volume."""
        tsdf_mesh_path = self.config.output_dir / "tsdf_adaptive_mesh.ply"

        if not is_dry_run:
            try:
                import open3d as o3d
                import torch
                import gsplat

                rasterize_2dgs = getattr(gsplat, "rasterization_2dgs", None)
                if rasterize_2dgs is None:
                    from gsplat.rendering import rasterization_2dgs as rasterize_2dgs  # type: ignore

                volume = o3d.pipelines.integration.ScalableTSDFVolume(
                    voxel_length=float(tsdf_cfg.voxel_size),
                    sdf_trunc=float(tsdf_cfg.sdf_trunc),
                    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
                )

                device = torch.device(self.config.device)
                means = torch.tensor(surfel_state["means"], dtype=torch.float32, device=device)
                quats = torch.tensor(surfel_state["quats"], dtype=torch.float32, device=device)
                scales = torch.tensor(surfel_state["scales"], dtype=torch.float32, device=device)
                opas = torch.tensor(surfel_state["opacities"], dtype=torch.float32, device=device)
                sh = torch.tensor(surfel_state["sh_coeffs"], dtype=torch.float32, device=device)

                rast_sig = inspect.signature(rasterize_2dgs)
                supports_depth_mode = "depth_mode" in rast_sig.parameters
                self._last_rendered_depths = {}

                with torch.no_grad():
                    for v in train_views:
                        w2c_t = torch.tensor(v.w2c, dtype=torch.float32, device=device).unsqueeze(0)
                        K_t = torch.tensor(v.K, dtype=torch.float32, device=device).unsqueeze(0)
                        tsdf_rast_kwargs: dict[str, Any] = {
                            "means": means,
                            "quats": quats,
                            "scales": scales,
                            "opacities": opas,
                            "colors": sh,
                            "viewmats": w2c_t,
                            "Ks": K_t,
                            "width": v.width,
                            "height": v.height,
                            "near_plane": self.config.near_plane,
                            "far_plane": self.config.far_plane,
                            "sh_degree": self.config.sh_degree,
                            "render_mode": "RGB+ED",
                            "packed": False,
                        }
                        if supports_depth_mode:
                            tsdf_rast_kwargs["depth_mode"] = self.config.depth_mode

                        out = rasterize_2dgs(**tsdf_rast_kwargs)
                        render_colors = out[0][0]
                        render_alphas = out[1][0, ..., 0]
                        rgb = torch.clamp(render_colors[..., :3], 0.0, 1.0)
                        if (
                            self.config.depth_mode == "median"
                            and len(out) > 5
                            and out[5] is not None
                            and hasattr(out[5], "shape")
                            and out[5].ndim >= 3
                        ):
                            depth = out[5][0, ..., 0]
                        elif render_colors.shape[-1] >= 4:
                            depth = render_colors[..., 3]
                        else:
                            continue

                        depth = torch.where(render_alphas > 0.5, depth, torch.zeros_like(depth))
                        rgb_u8 = (rgb.cpu().numpy() * 255.0).astype(np.uint8)
                        depth_f32 = depth.cpu().numpy().astype(np.float32)
                        self._last_rendered_depths[v.view_id] = depth_f32.copy()

                        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                            o3d.geometry.Image(np.ascontiguousarray(rgb_u8)),
                            o3d.geometry.Image(np.ascontiguousarray(depth_f32)),
                            depth_scale=1.0,
                            depth_trunc=float(self.config.far_plane),
                            convert_rgb_to_intensity=False,
                        )
                        intrinsic = o3d.camera.PinholeCameraIntrinsic(
                            v.width,
                            v.height,
                            float(v.K[0, 0]),
                            float(v.K[1, 1]),
                            float(v.K[0, 2]),
                            float(v.K[1, 2]),
                        )
                        volume.integrate(rgbd, intrinsic, v.w2c.astype(np.float64))

                mesh = volume.extract_triangle_mesh()
                mesh.compute_vertex_normals()
                o3d.io.write_triangle_mesh(str(tsdf_mesh_path), mesh)
                return tsdf_mesh_path
            except Exception as exc:
                if not (self.config.dry_run or self.config.allow_cpu_fallback):
                    raise RuntimeError(
                        f"2DGS GPU TSDF extraction failed on {self.config.object_id}: {exc}"
                    ) from exc
                logger.warning(
                    "Dry-run/fallback TSDF extraction active (%s); writing fallback bounding mesh.",
                    exc,
                )

        verts, faces = _make_watertight_box_mesh(tsdf_cfg.bbox_min, tsdf_cfg.bbox_max)
        write_triangle_mesh_ply(tsdf_mesh_path, verts, faces)
        return tsdf_mesh_path


# ---------------------------------------------------------------------------
# Synthetic View Helper (for Dry-Run CLI & Unit Tests)
# ---------------------------------------------------------------------------


def make_synthetic_ring_views(
    n_train: int = 6,
    n_val: int = 0,
    n_test: int = 0,
    *,
    radius: float = 0.5,
    width: int = 128,
    height: int = 128,
) -> list[ViewSample]:
    """Generate calibrated ring camera views with foreground masks for testing."""
    views: list[ViewSample] = []
    focal = 1.2 * max(width, height)
    K = np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    yy, xx = np.mgrid[0:height, 0:width]
    mask = (
        ((xx - width * 0.5) / (0.3 * width)) ** 2
        + ((yy - height * 0.5) / (0.3 * height)) ** 2
        <= 1.0
    ).astype(np.float32)

    total = n_train + n_val + n_test
    splits: list[Literal["train", "val", "test"]] = (
        ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    )
    for idx, split in enumerate(splits):
        theta = 2.0 * math.pi * idx / max(1, total)
        cam_pos = np.array(
            [radius * math.cos(theta), radius * math.sin(theta), 0.15 * radius],
            dtype=np.float64,
        )
        forward = -cam_pos / np.linalg.norm(cam_pos)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, up)
        right /= np.maximum(np.linalg.norm(right), 1e-8)
        true_up = np.cross(right, forward)

        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = right
        c2w[:3, 1] = -true_up
        c2w[:3, 2] = forward
        c2w[:3, 3] = cam_pos
        w2c = np.linalg.inv(c2w).astype(np.float32)

        img = np.zeros((height, width, 3), dtype=np.float32)
        img[..., 0] = 0.7 * mask + 1.0 * (1.0 - mask)
        img[..., 1] = 0.4 * mask + 1.0 * (1.0 - mask)
        img[..., 2] = 0.3 * mask + 1.0 * (1.0 - mask)

        views.append(
            ViewSample(
                view_id=f"{split}_{idx:03d}",
                split=split,
                K=K,
                w2c=w2c,
                width=width,
                height=height,
                image=img,
                mask=mask.copy(),
            )
        )
    return views


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PhysCert3D unified zero-custom-CUDA-compile 2DGS gsplat runner."
    )
    parser.add_argument("--object-id", type=str, default="dryrun_tool")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/2dgs_gsplat_dryrun")
    )
    parser.add_argument(
        "--d-min",
        type=float,
        default=0.004,
        help="Caliper minimum thickness in meters (enforces voxel_size <= d_min / 20).",
    )
    parser.add_argument(
        "--num-views",
        type=int,
        default=6,
        help="Number of synthetic train views when running --dry-run.",
    )
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument(
        "--closure-modes",
        nargs="+",
        default=list(CLOSURE_MODES),
        choices=list(CLOSURE_MODES),
    )
    parser.add_argument("--dry-run", action="store_true", help="Run CPU dry-run/mock mode.")
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="Fall back to CPU dry-run when CUDA/gsplat are unavailable.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    cfg = Runner2DGSConfig(
        object_id=args.object_id,
        output_dir=args.output_dir,
        d_min=args.d_min,
        num_steps=args.steps,
        dry_run_steps=args.steps,
        closure_modes=tuple(args.closure_modes),
        dry_run=args.dry_run,
        allow_cpu_fallback=args.allow_cpu_fallback,
    )
    views = make_synthetic_ring_views(n_train=args.num_views, n_val=2, n_test=2)
    runner = Runner2DGSGsplat(cfg)
    result = runner.run(views)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
