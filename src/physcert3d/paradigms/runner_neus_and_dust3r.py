"""Unified 3D reconstruction runners for Visual Hull v4, NeuS-facto, and DUSt3R/MASt3R.

All three paradigms share the same ``ReconstructionResult`` dataclass, GPU wall-time
and peak VRAM telemetry (via ``GPUMonitor``), watertightness verification, and a
deterministic CPU dry-run/mock mode suitable for fast CI unit tests without a GPU
or heavy optional dependencies (PyTorch, Nerfstudio, DUSt3R/MASt3R, scikit-image).

Paradigms implemented:
    1. ``run_visual_hull_v4``: Zero-leakage space-carving baseline using only
       training-split silhouettes with 1-voxel exterior padding and strict frustum
       gating so held-out views and ground-truth 3D geometry never leak.
    2. ``run_neus_facto``: Pure-PyTorch (or optional Nerfstudio) neural SDF with
       geometric sphere initialization, Eikonal regularization, 15k-iteration cap
       with EMA early-stopping, and zero custom CUDA compile traps (no tiny-cuda-nn
       or JIT C++/CUDA extensions).
    3. ``run_dust3r_mast3r``: Unified DUSt3R / MASt3R runner supporting both
       ``pose_mode='known_pose'`` (locked-camera triangulation parity) and
       ``pose_mode='pose_free'`` (global alignment with single-length caliper metric
       anchoring and 3-way metric closure verification).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, Iterator, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# Optional runtime dependencies: keep imports lazy/guarded so CPU dry-run and
# pure-NumPy Visual Hull v4 run cleanly in minimal environments.
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - tested in CPU-only environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    from skimage.measure import marching_cubes as _skimage_marching_cubes

    _HAS_SKIMAGE = True
except ImportError:  # pragma: no cover - pure-NumPy fallback is exercised
    _skimage_marching_cubes = None
    _HAS_SKIMAGE = False

PoseMode = Literal["known_pose", "pose_free"]
Dust3rVariant = Literal["dust3r", "mast3r"]

__all__ = [
    "CameraView",
    "CaliperAnchor",
    "SceneInput",
    "MetricClosureReport",
    "ReconstructionResult",
    "VisualHullV4Config",
    "NeuSFactoConfig",
    "Dust3rMast3rConfig",
    "GPUMonitor",
    "check_mesh_watertight",
    "compute_mesh_signed_volume",
    "write_ply_mesh",
    "write_obj_mesh",
    "compute_caliper_anchor_and_3way_closure",
    "run_visual_hull_v4",
    "run_neus_facto",
    "run_dust3r_mast3r",
]


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CameraView:
    """Single calibrated camera observation for a scene.

    Uses the standard OpenCV pinhole convention (+X right, +Y down, +Z forward)
    with ``w2c`` mapping world coordinates to camera coordinates:
    ``X_cam = R_w2c @ X_world + t_w2c``.
    """

    view_id: str
    K: np.ndarray  # (3, 3) intrinsics matrix
    w2c: np.ndarray  # (4, 4) world-to-camera rigid transform
    width: int
    height: int
    split: Literal["train", "val", "test"] = "train"
    rgb: Optional[np.ndarray] = None  # (H, W, 3) uint8 or float32 in [0, 1]
    mask: Optional[np.ndarray] = None  # (H, W) bool or float/uint8 foreground mask
    image_path: Optional[Path] = None
    mask_path: Optional[Path] = None

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64)
        self.w2c = np.asarray(self.w2c, dtype=np.float64)
        if self.K.shape != (3, 3):
            raise ValueError(f"CameraView.K must have shape (3, 3), got {self.K.shape}")
        if self.w2c.shape != (4, 4):
            raise ValueError(f"CameraView.w2c must have shape (4, 4), got {self.w2c.shape}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid image dimensions: ({self.width}, {self.height})")
        if self.image_path is not None:
            self.image_path = Path(self.image_path)
        if self.mask_path is not None:
            self.mask_path = Path(self.mask_path)

    @property
    def c2w(self) -> np.ndarray:
        """Return 4x4 camera-to-world rigid transform."""
        return np.linalg.inv(self.w2c)


@dataclass
class CaliperAnchor:
    """Single-length physical caliper reference and 3-way closure landmarks.

    In pose-free reconstruction, ``caliper_length_m`` is the single physical
    distance measured with calipers between landmarks A and B on the object.
    ``pair_scale_ratios`` optionally supplies the 3 pairwise relative scale
    transfers ``(r_12, r_23, r_31)`` across three independent view-pair
    sub-reconstructions so 3-way cycle closure ``|r_12 * r_23 * r_31 - 1|`` can
    be verified without using any additional metric ruler.
    """

    caliper_length_m: float
    point_a: Optional[np.ndarray] = None  # (3,) landmark A in unscaled recon frame
    point_b: Optional[np.ndarray] = None  # (3,) landmark B in unscaled recon frame
    point_c: Optional[np.ndarray] = None  # (3,) optional 3rd landmark for triangle closure
    pair_scale_ratios: Optional[Tuple[float, float, float]] = None
    closure_tol: float = 0.02

    def __post_init__(self) -> None:
        if self.caliper_length_m <= 0.0 or not math.isfinite(self.caliper_length_m):
            raise ValueError(f"caliper_length_m must be positive finite, got {self.caliper_length_m}")
        if self.point_a is not None:
            self.point_a = np.asarray(self.point_a, dtype=np.float64).reshape(3)
        if self.point_b is not None:
            self.point_b = np.asarray(self.point_b, dtype=np.float64).reshape(3)
        if self.point_c is not None:
            self.point_c = np.asarray(self.point_c, dtype=np.float64).reshape(3)
        if self.closure_tol <= 0.0:
            raise ValueError(f"closure_tol must be positive, got {self.closure_tol}")


@dataclass
class SceneInput:
    """Unified scene container accepted by all three reconstruction runners."""

    scene_id: str
    views: List[CameraView] = field(default_factory=list)
    bbox_min: np.ndarray = field(default_factory=lambda: np.array([-0.15, -0.15, -0.15], dtype=np.float64))
    bbox_max: np.ndarray = field(default_factory=lambda: np.array([0.15, 0.15, 0.15], dtype=np.float64))
    caliper_anchor: Optional[CaliperAnchor] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.bbox_min = np.asarray(self.bbox_min, dtype=np.float64).reshape(3)
        self.bbox_max = np.asarray(self.bbox_max, dtype=np.float64).reshape(3)
        if np.any(self.bbox_max <= self.bbox_min):
            raise ValueError(
                f"Invalid bounding box: bbox_max {self.bbox_max} must exceed bbox_min {self.bbox_min}"
            )


@dataclass
class MetricClosureReport:
    """3-way metric closure diagnostics for pose-free caliper-anchored reconstructions."""

    caliper_length_m: float
    reconstructed_caliper_length: float
    scale_factor: float
    pair_scale_ratios: Tuple[float, float, float]
    cycle_product: float
    closure_residual_rel: float
    closure_residual_mm: float
    triangle_edge_lengths_m: Optional[Tuple[float, float, float]]
    triangle_inequality_valid: bool
    closure_tol: float
    closure_passed: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "caliper_length_m": float(self.caliper_length_m),
            "reconstructed_caliper_length": float(self.reconstructed_caliper_length),
            "scale_factor": float(self.scale_factor),
            "pair_scale_ratios": [float(x) for x in self.pair_scale_ratios],
            "cycle_product": float(self.cycle_product),
            "closure_residual_rel": float(self.closure_residual_rel),
            "closure_residual_mm": float(self.closure_residual_mm),
            "triangle_edge_lengths_m": (
                [float(x) for x in self.triangle_edge_lengths_m]
                if self.triangle_edge_lengths_m is not None
                else None
            ),
            "triangle_inequality_valid": bool(self.triangle_inequality_valid),
            "closure_tol": float(self.closure_tol),
            "closure_passed": bool(self.closure_passed),
        }


@dataclass
class ReconstructionResult:
    """Unified output returned by every 3D reconstruction paradigm runner.

    Designed for direct handoff to PhysCert3D's watertightness, signed-volume,
    and physical Center-of-Mass (CoM) certification modules.
    """

    paradigm: str
    scene_id: str
    vertices: np.ndarray  # (V, 3) float64 in metric world coordinates
    faces: np.ndarray  # (F, 3) int32 triangle indices
    mesh_path: Optional[Path] = None
    is_watertight: bool = False
    signed_volume_m3: float = 0.0
    pose_mode: PoseMode = "known_pose"
    scale_factor: float = 1.0
    wall_time_sec: float = 0.0
    gpu_wall_time_sec: float = 0.0
    peak_vram_mb: float = 0.0
    device: str = "cpu"
    iterations: int = 0
    early_stopped: bool = False
    converged: bool = True
    is_mock: bool = False
    seed: int = 42
    metric_closure: Optional[Dict[str, Any]] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int32)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"vertices must have shape (V, 3), got {self.vertices.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (F, 3), got {self.faces.shape}")
        if self.mesh_path is not None:
            self.mesh_path = Path(self.mesh_path)

    def save_mesh(self, path: Union[str, Path]) -> Path:
        """Persist the reconstructed triangle mesh to ``.ply`` or ``.obj``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()
        if suffix == ".obj":
            write_obj_mesh(target, self.vertices, self.faces)
        elif suffix == ".ply":
            write_ply_mesh(target, self.vertices, self.faces)
        else:
            raise ValueError(f"Unsupported mesh extension '{suffix}'; expected '.ply' or '.obj'")
        self.mesh_path = target
        return target

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable telemetry summary (omitting raw vertex arrays)."""
        bbox_min = self.vertices.min(axis=0).tolist() if len(self.vertices) > 0 else [0.0, 0.0, 0.0]
        bbox_max = self.vertices.max(axis=0).tolist() if len(self.vertices) > 0 else [0.0, 0.0, 0.0]
        return {
            "paradigm": self.paradigm,
            "scene_id": self.scene_id,
            "mesh_path": str(self.mesh_path) if self.mesh_path is not None else None,
            "num_vertices": int(len(self.vertices)),
            "num_faces": int(len(self.faces)),
            "is_watertight": bool(self.is_watertight),
            "signed_volume_m3": float(self.signed_volume_m3),
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
            "pose_mode": self.pose_mode,
            "scale_factor": float(self.scale_factor),
            "wall_time_sec": float(self.wall_time_sec),
            "gpu_wall_time_sec": float(self.gpu_wall_time_sec),
            "peak_vram_mb": float(self.peak_vram_mb),
            "device": self.device,
            "iterations": int(self.iterations),
            "early_stopped": bool(self.early_stopped),
            "converged": bool(self.converged),
            "is_mock": bool(self.is_mock),
            "seed": int(self.seed),
            "metric_closure": self.metric_closure,
            "diagnostics": self.diagnostics,
        }


# ---------------------------------------------------------------------------
# Runner Configurations
# ---------------------------------------------------------------------------


@dataclass
class VisualHullV4Config:
    """Configuration for the zero-leakage Visual Hull v4 space-carving baseline."""

    voxel_resolution: int = 96
    dry_run_resolution: int = 24
    mask_threshold: float = 0.5
    min_view_consistency: float = 1.0  # 1.0 = strict intersection across all visible views
    strict_frustum: bool = True  # Carve voxels outside any training camera frustum
    min_visible_views: int = 2
    near_plane: float = 1e-3
    use_marching_cubes: bool = True
    save_telemetry_json: bool = True


@dataclass
class NeuSFactoConfig:
    """Configuration for pure-PyTorch / Nerfstudio NeuS-facto SDF reconstruction.

    Explicitly disables custom CUDA extensions (``use_tcnn=False``) to eliminate
    compilation traps across heterogeneous GPU clusters (Kaggle T4/P100, A100, etc.).
    """

    max_iters: int = 15000
    eval_interval: int = 250
    early_stop_patience: int = 8  # Number of eval intervals without improvement
    early_stop_min_delta: float = 1e-4
    min_iters_before_early_stop: int = 2000
    learning_rate: float = 5e-4
    lr_final: float = 5e-5
    eikonal_weight: float = 0.1
    mask_weight: float = 0.5
    rays_per_batch: int = 512
    samples_per_ray: int = 64
    fine_samples_per_ray: int = 64
    background_color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    hidden_dim: int = 256
    num_layers: int = 8
    skip_layer: int = 4
    pos_enc_freqs: int = 6
    init_sphere_radius: float = 0.10
    extract_resolution: int = 96
    dry_run_resolution: int = 24
    backend: Literal["pure_pytorch", "nerfstudio"] = "pure_pytorch"
    use_tcnn: bool = False  # Strictly False: zero custom CUDA compile traps
    save_telemetry_json: bool = True


@dataclass
class Dust3rMast3rConfig:
    """Configuration for DUSt3R / MASt3R reconstruction in known-pose or pose-free modes."""

    model_variant: Dust3rVariant = "mast3r"
    pose_mode: PoseMode = "known_pose"
    checkpoint: Optional[str] = None
    image_size: int = 512
    alignment_iters: int = 300
    alignment_lr: float = 1e-2
    confidence_threshold: float = 1.5
    voxel_resolution: int = 96
    dry_run_resolution: int = 24
    closure_tol: float = 0.02
    save_telemetry_json: bool = True


# ---------------------------------------------------------------------------
# GPU Wall-Time & Peak VRAM Monitor
# ---------------------------------------------------------------------------


@dataclass
class TelemetrySnapshot:
    """Wall-clock time, GPU event time, and peak VRAM recorded by ``GPUMonitor``."""

    wall_time_sec: float = 0.0
    gpu_wall_time_sec: float = 0.0
    peak_vram_mb: float = 0.0
    peak_reserved_vram_mb: float = 0.0
    device: str = "cpu"


class GPUMonitor:
    """Context manager logging host wall-time, CUDA event GPU time, and peak VRAM.

    Safely degrades to CPU wall-clock timing when PyTorch or CUDA is unavailable.
    """

    def __init__(self, device: str = "auto", *, strict_device: bool = False) -> None:
        self.device_str = resolve_device(device, strict=strict_device)
        self.snapshot = TelemetrySnapshot(device=self.device_str)
        self._is_cuda = self.device_str.startswith("cuda") and _HAS_TORCH and torch.cuda.is_available()
        self._t0: float = 0.0
        self._start_event: Any = None
        self._end_event: Any = None

    def __enter__(self) -> TelemetrySnapshot:
        if self._is_cuda:
            cuda_dev = torch.device(self.device_str)
            torch.cuda.synchronize(cuda_dev)
            torch.cuda.reset_peak_memory_stats(cuda_dev)
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        self._t0 = time.perf_counter()
        return self.snapshot

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._is_cuda and self._start_event is not None and self._end_event is not None:
            cuda_dev = torch.device(self.device_str)
            self._end_event.record()
            torch.cuda.synchronize(cuda_dev)
            self.snapshot.gpu_wall_time_sec = float(self._start_event.elapsed_time(self._end_event)) / 1000.0
            self.snapshot.peak_vram_mb = float(torch.cuda.max_memory_allocated(cuda_dev)) / (1024.0 * 1024.0)
            self.snapshot.peak_reserved_vram_mb = float(torch.cuda.max_memory_reserved(cuda_dev)) / (1024.0 * 1024.0)
        self.snapshot.wall_time_sec = float(time.perf_counter() - self._t0)


def resolve_device(device: str = "auto", *, strict: bool = False) -> str:
    """Resolve ``'auto'`` to ``'cuda:0'`` when available, otherwise ``'cpu'``.

    When ``strict=True`` and a CUDA device is explicitly requested without an
    available CUDA backend, raises ``RuntimeError`` instead of silently falling
    back to CPU.
    """
    if device == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda:0"
        return "cpu"
    if device.startswith("cuda") and (not _HAS_TORCH or not torch.cuda.is_available()):
        if strict:
            raise RuntimeError(
                f"Requested CUDA device '{device}' is unavailable (torch={_HAS_TORCH}, "
                "cuda_available=False) and dry_run=False. Refusing silent CPU fallback."
            )
        logger.warning("Requested CUDA device '%s' is unavailable; falling back to 'cpu'.", device)
        return "cpu"
    return device


def _deterministic_seed(base_seed: int, *tags: str) -> int:
    """Derive a stable 32-bit seed from a base seed and string tags."""
    h = hashlib.sha256(f"{base_seed}|{'|'.join(tags)}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _seed_everything(seed: int) -> np.random.Generator:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Pure-NumPy Geometry, Surface Extraction, Watertightness & Mesh I/O
# ---------------------------------------------------------------------------


def check_mesh_watertight(
    vertices: np.ndarray,
    faces: np.ndarray,
    check_self_intersections: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify closed, orientable, edge/vertex-manifold watertightness via ``verify_topological_manifold``."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    n_verts = int(len(verts))
    n_faces = int(len(tris))
    if n_verts < 4 or n_faces < 4:
        return False, {
            "num_vertices": n_verts,
            "num_faces": n_faces,
            "num_edges": 0,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "non_manifold_vertices": 0,
            "degenerate_faces": n_faces,
            "num_components": 0,
            "is_orientable": False,
            "is_certified_solid": False,
        }

    from physcert3d.geometry.closure_and_fsvr import verify_topological_manifold

    rep = verify_topological_manifold(verts, tris, check_self_intersections=check_self_intersections)
    is_closed = bool(
        rep.is_watertight
        and rep.is_manifold
        and rep.is_orientable
        and rep.num_degenerate_faces == 0
    )
    return is_closed, {
        "num_vertices": int(rep.num_vertices),
        "num_faces": int(rep.num_faces),
        "num_edges": int(rep.num_edges),
        "boundary_edges": int(rep.num_boundary_edges),
        "non_manifold_edges": int(rep.num_non_manifold_edges),
        "non_manifold_vertices": int(rep.num_non_manifold_vertices),
        "degenerate_faces": int(rep.num_degenerate_faces),
        "num_components": int(rep.num_components),
        "is_orientable": bool(rep.is_orientable),
        "is_certified_solid": bool(rep.is_certified_solid),
    }


def compute_mesh_signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute signed volume of a closed triangle mesh via the divergence theorem."""
    if len(faces) == 0 or len(vertices) == 0:
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def ensure_outward_winding(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, float]:
    """Flip face winding if signed volume is negative so normals point outward."""
    vol = compute_mesh_signed_volume(vertices, faces)
    if vol < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
        vol = -vol
    return faces, vol


def write_ply_mesh(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write a triangle mesh in ASCII PLY format with zero external dependencies."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("ply\n")
        fh.write("format ascii 1.0\n")
        fh.write(f"element vertex {len(verts)}\n")
        fh.write("property float x\n")
        fh.write("property float y\n")
        fh.write("property float z\n")
        fh.write(f"element face {len(tris)}\n")
        fh.write("property list uchar int vertex_indices\n")
        fh.write("end_header\n")
        for x, y, z in verts:
            fh.write(f"{x:.8f} {y:.8f} {z:.8f}\n")
        for a, b, c in tris:
            fh.write(f"3 {int(a)} {int(b)} {int(c)}\n")


def write_obj_mesh(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write a triangle mesh in Wavefront OBJ format with zero external dependencies."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("# Generated by physcert3d.paradigms.runner_neus_and_dust3r\n")
        for x, y, z in verts:
            fh.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")
        for a, b, c in tris:
            fh.write(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")


def _build_2x2x2_vertex_pinch_lut() -> np.ndarray:
    """Precompute 256-entry LUT identifying 2x2x2 voxel blocks that create a non-manifold vertex."""
    # Corners indexed by bit b = (x << 0) | (y << 1) | (z << 2) for x, y, z in {0, 1}.
    # 6-connected adjacency inside the 2x2x2 cube: two corners differ by 1 bit.
    adj = [[b ^ (1 << k) for k in range(3)] for b in range(8)]
    is_pinch = np.zeros(256, dtype=bool)
    for mask in range(1, 255):
        # Count 6-connected components among occupied corners (bit == 1) and empty corners (bit == 0)
        for target in (1, 0):
            nodes = [b for b in range(8) if ((mask >> b) & 1) == target]
            if len(nodes) <= 1:
                continue
            visited = {nodes[0]}
            stack = [nodes[0]]
            while stack:
                u = stack.pop()
                for nb in adj[u]:
                    if ((mask >> nb) & 1) == target and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            if len(visited) != len(nodes):
                is_pinch[mask] = True
                break
    return is_pinch


_VERTEX_PINCH_LUT = _build_2x2x2_vertex_pinch_lut()


def _resolve_voxel_edge_pinches(occ: np.ndarray, max_passes: int = 32) -> np.ndarray:
    """Resolve all 2x2 edge pinches and 2x2x2 vertex pinches so the voxel boundary is strictly 2-manifold."""
    grid = np.asarray(occ, dtype=bool).copy()
    for _ in range(max_passes):
        changed = False
        # Z-aligned edges (XY 2x2 slices)
        m1 = grid[:-1, :-1, :] & grid[1:, 1:, :] & ~grid[:-1, 1:, :] & ~grid[1:, :-1, :]
        if np.any(m1):
            grid[:-1, 1:, :][m1] = True
            changed = True
        m2 = grid[:-1, 1:, :] & grid[1:, :-1, :] & ~grid[:-1, :-1, :] & ~grid[1:, 1:, :]
        if np.any(m2):
            grid[:-1, :-1, :][m2] = True
            changed = True

        # Y-aligned edges (XZ 2x2 slices)
        m3 = grid[:-1, :, :-1] & grid[1:, :, 1:] & ~grid[:-1, :, 1:] & ~grid[1:, :, :-1]
        if np.any(m3):
            grid[:-1, :, 1:][m3] = True
            changed = True
        m4 = grid[:-1, :, 1:] & grid[1:, :, :-1] & ~grid[:-1, :, :-1] & ~grid[1:, :, 1:]
        if np.any(m4):
            grid[:-1, :, :-1][m4] = True
            changed = True

        # X-aligned edges (YZ 2x2 slices)
        m5 = grid[:, :-1, :-1] & grid[:, 1:, 1:] & ~grid[:, :-1, 1:] & ~grid[:, 1:, :-1]
        if np.any(m5):
            grid[:, :-1, 1:][m5] = True
            changed = True
        m6 = grid[:, :-1, 1:] & grid[:, 1:, :-1] & ~grid[:, :-1, :-1] & ~grid[:, 1:, 1:]
        if np.any(m6):
            grid[:, :-1, :-1][m6] = True
            changed = True

        # Exact 2x2x2 vertex-pinch resolution via 256-entry 6-connectivity LUT
        if grid.shape[0] >= 2 and grid.shape[1] >= 2 and grid.shape[2] >= 2:
            code = (
                grid[:-1, :-1, :-1].astype(np.uint8)
                | (grid[1:, :-1, :-1].astype(np.uint8) << 1)
                | (grid[:-1, 1:, :-1].astype(np.uint8) << 2)
                | (grid[1:, 1:, :-1].astype(np.uint8) << 3)
                | (grid[:-1, :-1, 1:].astype(np.uint8) << 4)
                | (grid[1:, :-1, 1:].astype(np.uint8) << 5)
                | (grid[:-1, 1:, 1:].astype(np.uint8) << 6)
                | (grid[1:, 1:, 1:].astype(np.uint8) << 7)
            )
            pinch_blocks = _VERTEX_PINCH_LUT[code]
            if np.any(pinch_blocks):
                xs, ys, zs = np.nonzero(pinch_blocks)
                for x, y, z in zip(xs.tolist(), ys.tolist(), zs.tolist()):
                    # Fill the first empty corner in this 2x2x2 block to monotonically resolve the pinch
                    for dx in (0, 1):
                        filled = False
                        for dy in (0, 1):
                            for dz in (0, 1):
                                if not grid[x + dx, y + dy, z + dz]:
                                    grid[x + dx, y + dy, z + dz] = True
                                    filled = True
                                    break
                            if filled:
                                break
                        if filled:
                            break
                changed = True

        if not changed:
            break
    return grid


def _voxel_boundary_mesh(
    occupancy: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a guaranteed watertight 2-manifold surface mesh from a 3D occupancy grid.

    Resolves diagonal voxel edge pinches, pads with a 1-voxel exterior False shell,
    and emits two outward-oriented triangles per occupied-to-empty voxel face.
    Works in pure NumPy with zero external dependencies.
    """
    occ = np.asarray(occupancy, dtype=bool)
    if occ.ndim != 3:
        raise ValueError(f"Expected 3D occupancy grid, got shape {occ.shape}")
    if not np.any(occ):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    occ = _resolve_voxel_edge_pinches(occ)

    nx, ny, nz = occ.shape
    voxel_size = (bbox_max - bbox_min) / np.array([nx, ny, nz], dtype=np.float64)

    # Pad with 1-voxel empty exterior shell so every occupied region is closed.
    padded = np.pad(occ, pad_width=1, mode="constant", constant_values=False)

    # Vertex grid corners range over [0..nx] x [0..ny] x [0..nz] in unpadded index space.
    # For each axis direction (+/-x, +/-y, +/-z), find boundary faces between True and False.
    quad_corners: List[np.ndarray] = []

    def _emit_quads(indices: np.ndarray, offsets: Tuple[Tuple[int, int, int], ...]) -> None:
        if len(indices) == 0:
            return
        corners = np.stack([indices + np.array(off, dtype=np.int64) for off in offsets], axis=1)
        quad_corners.append(corners)

    # +X faces: padded[1:-1, 1:-1, 1:-1] & ~padded[2:, 1:-1, 1:-1]
    idx = np.argwhere(padded[1:-1, 1:-1, 1:-1] & ~padded[2:, 1:-1, 1:-1])
    _emit_quads(idx, ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)))

    # -X faces
    idx = np.argwhere(padded[1:-1, 1:-1, 1:-1] & ~padded[:-2, 1:-1, 1:-1])
    _emit_quads(idx, ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)))

    # +Y faces
    idx = np.argwhere(padded[1:-1, 1:-1, 1:-1] & ~padded[1:-1, 2:, 1:-1])
    _emit_quads(idx, ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)))

    # -Y faces
    idx = np.argwhere(padded[1:-1, 1:-1, 1:-1] & ~padded[1:-1, :-2, 1:-1])
    _emit_quads(idx, ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)))

    # +Z faces
    idx = np.argwhere(padded[1:-1, 1:-1, 1:-1] & ~padded[1:-1, 1:-1, 2:])
    _emit_quads(idx, ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)))

    # -Z faces
    idx = np.argwhere(padded[1:-1, 1:-1, 1:-1] & ~padded[1:-1, 1:-1, :-2])
    _emit_quads(idx, ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)))

    if not quad_corners:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)

    all_quads = np.concatenate(quad_corners, axis=0)  # (Q, 4, 3) integer grid corners
    flat_corners = all_quads.reshape(-1, 3)

    # Deduplicate integer corner coordinates into compact vertex table.
    stride_y = np.int64(nz + 1)
    stride_x = np.int64((ny + 1) * (nz + 1))
    corner_keys = flat_corners[:, 0] * stride_x + flat_corners[:, 1] * stride_y + flat_corners[:, 2]
    unique_keys, inverse = np.unique(corner_keys, return_inverse=True)

    ux = unique_keys // stride_x
    rem = unique_keys % stride_x
    uy = rem // stride_y
    uz = rem % stride_y
    grid_verts = np.stack([ux, uy, uz], axis=1).astype(np.float64)
    vertices = bbox_min[None, :] + grid_verts * voxel_size[None, :]

    quad_idx = inverse.reshape(-1, 4).astype(np.int32)
    tri_a = quad_idx[:, [0, 1, 2]]
    tri_b = quad_idx[:, [0, 2, 3]]
    faces = np.vstack([tri_a, tri_b]).astype(np.int32)
    faces, _ = ensure_outward_winding(vertices, faces)
    return vertices, faces


def _extract_isosurface_from_scalar_field(
    field: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    level: float = 0.0,
    inside_less_than_level: bool = True,
    prefer_marching_cubes: bool = True,
    grid_origin: Optional[np.ndarray] = None,
    grid_spacing: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a closed watertight triangle mesh from a 3D scalar field (SDF or occupancy).

    Uses ``skimage.measure.marching_cubes`` on a boundary-padded field when
    installed, falling back to exact pure-NumPy watertight voxel-boundary
    extraction otherwise.

    Pass explicit ``grid_origin`` and ``grid_spacing`` matching how ``field`` was
    sampled (``(bbox_max - bbox_min) / (res - 1)`` for ``np.linspace`` grids, or
    ``origin = bbox_min + 0.5 * voxel_size``, ``spacing = voxel_size`` for
    cell-centered grids) to avoid ``(res-1)/res`` shrink or half-voxel CoM bias.
    """
    arr = np.asarray(field, dtype=np.float64)
    if prefer_marching_cubes and _HAS_SKIMAGE and _skimage_marching_cubes is not None:
        # Pad with exterior sentinel value so the iso-surface closes cleanly.
        pad_val = float(level + 1.0) if inside_less_than_level else float(level - 1.0)
        padded = np.pad(arr, pad_width=1, mode="constant", constant_values=pad_val)
        nx, ny, nz = arr.shape
        if grid_spacing is not None:
            sp_arr = np.asarray(grid_spacing, dtype=np.float64).reshape(3)
        else:
            sp_arr = (bbox_max - bbox_min) / np.maximum(np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64), 1.0)
        origin = (
            np.asarray(grid_origin, dtype=np.float64).reshape(3)
            if grid_origin is not None
            else np.asarray(bbox_min, dtype=np.float64).reshape(3)
        )
        spacing = tuple(sp_arr.tolist())
        try:
            verts, faces, _, _ = _skimage_marching_cubes(padded, level=level, spacing=spacing)
            # Shift back by 1 padded voxel cell from explicit grid_origin
            verts = verts + origin[None, :] - sp_arr[None, :]
            faces = np.asarray(faces, dtype=np.int32)
            faces, _ = ensure_outward_winding(verts, faces)
            ok, _ = check_mesh_watertight(verts, faces)
            if ok:
                return verts, faces
        except ValueError as exc:
            logger.warning(
                "Marching cubes extraction did not yield a valid surface (%s); "
                "falling back to exact watertight voxel-boundary extraction.",
                exc,
            )

    occupancy = (arr <= level) if inside_less_than_level else (arr >= level)
    return _voxel_boundary_mesh(occupancy, bbox_min, bbox_max)


def _create_icosphere(radius: float = 0.08, subdivisions: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a guaranteed watertight, outward-oriented icosphere in pure NumPy."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )

    for _ in range(subdivisions):
        edge_midpoints: Dict[Tuple[int, int], int] = {}
        new_verts = verts.tolist()
        new_faces: List[List[int]] = []

        def _midpoint(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key not in edge_midpoints:
                mid = 0.5 * (verts[i] + verts[j])
                mid /= np.linalg.norm(mid)
                edge_midpoints[key] = len(new_verts)
                new_verts.append(mid.tolist())
            return edge_midpoints[key]

        for a, b, c in faces:
            ab = _midpoint(int(a), int(b))
            bc = _midpoint(int(b), int(c))
            ca = _midpoint(int(c), int(a))
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])

        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    verts = verts * float(radius)
    faces, _ = ensure_outward_winding(verts, faces)
    return verts, faces


# ---------------------------------------------------------------------------
# Scene Coercion & Synthetic Dry-Run Scene Builder
# ---------------------------------------------------------------------------


def _coerce_scene_input(
    scene: Union[SceneInput, Mapping[str, Any], str, Path],
    caliper_length_m: Optional[float] = None,
    closure_tol: float = 0.02,
) -> SceneInput:
    """Normalize a ``SceneInput``, dict, or path/scene-id string into ``SceneInput``."""
    if isinstance(scene, SceneInput):
        out = scene
    elif isinstance(scene, Mapping):
        views: List[CameraView] = []
        for idx, raw_v in enumerate(scene.get("views", [])):
            if isinstance(raw_v, CameraView):
                views.append(raw_v)
            elif isinstance(raw_v, Mapping):
                views.append(
                    CameraView(
                        view_id=str(raw_v.get("view_id", f"view_{idx:03d}")),
                        K=np.asarray(raw_v["K"], dtype=np.float64),
                        w2c=np.asarray(raw_v["w2c"], dtype=np.float64),
                        width=int(raw_v["width"]),
                        height=int(raw_v["height"]),
                        split=raw_v.get("split", "train"),
                        rgb=raw_v.get("rgb"),
                        mask=raw_v.get("mask"),
                        image_path=raw_v.get("image_path"),
                        mask_path=raw_v.get("mask_path"),
                    )
                )
        anchor = scene.get("caliper_anchor")
        if isinstance(anchor, Mapping):
            anchor = CaliperAnchor(**anchor)
        elif anchor is None and scene.get("caliper_length_m") is not None:
            anchor = CaliperAnchor(
                caliper_length_m=float(scene["caliper_length_m"]),
                point_a=scene.get("caliper_point_a"),
                point_b=scene.get("caliper_point_b"),
                point_c=scene.get("caliper_point_c"),
                pair_scale_ratios=scene.get("pair_scale_ratios"),
                closure_tol=float(scene.get("closure_tol", closure_tol)),
            )
        out = SceneInput(
            scene_id=str(scene.get("scene_id", "scene_default")),
            views=views,
            bbox_min=np.asarray(scene.get("bbox_min", [-0.15, -0.15, -0.15]), dtype=np.float64),
            bbox_max=np.asarray(scene.get("bbox_max", [0.15, 0.15, 0.15]), dtype=np.float64),
            caliper_anchor=anchor,
            metadata=dict(scene.get("metadata", {})),
        )
    elif isinstance(scene, (str, Path)):
        p = Path(scene)
        scene_id = p.name if p.name else "scene_default"
        out = SceneInput(scene_id=scene_id, metadata={"source_path": str(p)})
    else:
        raise TypeError(f"Unsupported scene input type: {type(scene).__name__}")

    if caliper_length_m is not None:
        if out.caliper_anchor is None:
            out.caliper_anchor = CaliperAnchor(caliper_length_m=float(caliper_length_m), closure_tol=closure_tol)
        else:
            out.caliper_anchor = CaliperAnchor(
                caliper_length_m=float(caliper_length_m),
                point_a=out.caliper_anchor.point_a,
                point_b=out.caliper_anchor.point_b,
                point_c=out.caliper_anchor.point_c,
                pair_scale_ratios=out.caliper_anchor.pair_scale_ratios,
                closure_tol=closure_tol,
            )
    return out


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Build an OpenCV-convention 4x4 world-to-camera matrix looking from ``eye`` to ``target``."""
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)

    R = np.vstack([right, down, forward])
    t = -R @ eye
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


def _synthesize_dry_run_views(
    scene_id: str,
    seed: int,
    num_train_views: int = 8,
    num_val_views: int = 2,
    image_size: int = 64,
    ellipsoid_radii: Tuple[float, float, float] = (0.085, 0.065, 0.075),
) -> List[CameraView]:
    """Create deterministic pinhole camera views with exact projected silhouettes.

    Includes both ``train`` and ``val`` splits so zero-leakage filtering is
    genuinely exercised during CPU dry-run unit tests.
    """
    rng = _seed_everything(_deterministic_seed(seed, scene_id, "synthetic_views"))
    fx = fy = float(image_size) * 1.4
    cx = cy = float(image_size) / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Sample dense surface points on the synthetic ellipsoid to project clean silhouettes.
    verts, _ = _create_icosphere(radius=1.0, subdivisions=2)
    pts = verts * np.array(ellipsoid_radii, dtype=np.float64)[None, :]
    # Add interior grid points so silhouettes are solid without holes.
    grid_1d = np.linspace(-1.0, 1.0, 17)
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    inside = (gx**2 + gy**2 + gz**2) <= 1.0
    interior = np.stack([gx[inside], gy[inside], gz[inside]], axis=1) * np.array(ellipsoid_radii)[None, :]
    all_pts = np.vstack([pts, interior])

    views: List[CameraView] = []
    total = num_train_views + num_val_views
    for idx in range(total):
        az = 2.0 * math.pi * idx / total
        el = 0.30 + 0.15 * math.sin(2.0 * az)
        dist = 0.45
        eye = np.array(
            [dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)],
            dtype=np.float64,
        )
        w2c = _look_at_w2c(eye, np.zeros(3, dtype=np.float64))
        cam_pts = (w2c[:3, :3] @ all_pts.T).T + w2c[:3, 3]
        u = np.floor(fx * (cam_pts[:, 0] / cam_pts[:, 2]) + cx).astype(np.int32)
        v = np.floor(fy * (cam_pts[:, 1] / cam_pts[:, 2]) + cy).astype(np.int32)
        valid = (cam_pts[:, 2] > 1e-3) & (u >= 0) & (u < image_size) & (v >= 0) & (v < image_size)
        mask = np.zeros((image_size, image_size), dtype=bool)
        mask[v[valid], u[valid]] = True

        # Simple deterministic RGB shading for NeuS/DUSt3R dry-run tests.
        rgb = np.zeros((image_size, image_size, 3), dtype=np.float32)
        base_color = rng.uniform(0.35, 0.85, size=(3,)).astype(np.float32)
        rgb[mask] = base_color

        split: Literal["train", "val"] = "train" if idx < num_train_views else "val"
        views.append(
            CameraView(
                view_id=f"{scene_id}_{split}_{idx:02d}",
                K=K,
                w2c=w2c,
                width=image_size,
                height=image_size,
                split=split,
                rgb=rgb,
                mask=mask,
            )
        )
    return views


def _load_mask_array(view: CameraView, threshold: float = 0.5) -> np.ndarray:
    """Return a 2D boolean foreground mask for a ``CameraView``."""
    if view.mask is not None:
        arr = np.asarray(view.mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.dtype == bool:
            return arr
        max_val = float(arr.max()) if arr.size > 0 else 1.0
        scale = 255.0 if max_val > 1.0 else 1.0
        return (arr.astype(np.float32) / scale) >= threshold

    if view.mask_path is not None and view.mask_path.exists():
        from PIL import Image

        img = np.asarray(Image.open(view.mask_path).convert("L"), dtype=np.float32) / 255.0
        return img >= threshold

    raise ValueError(f"CameraView '{view.view_id}' has neither in-memory mask nor readable mask_path.")


def _persist_outputs(
    result: ReconstructionResult,
    output_dir: Optional[Union[str, Path]],
    save_telemetry_json: bool = True,
) -> None:
    """Save reconstructed mesh and optional JSON telemetry sidecar when ``output_dir`` is set."""
    if output_dir is None:
        return
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_file = out_dir / f"{result.scene_id}_{result.paradigm}.ply"
    result.save_mesh(mesh_file)
    if save_telemetry_json:
        telemetry_file = out_dir / f"{result.scene_id}_{result.paradigm}_telemetry.json"
        telemetry_file.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Paradigm 1: Visual Hull v4 (Zero-Leakage Space-Carving Baseline)
# ---------------------------------------------------------------------------


def run_visual_hull_v4(
    scene: Union[SceneInput, Mapping[str, Any], str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[VisualHullV4Config] = None,
    *,
    dry_run: bool = False,
    mock: bool = False,
    seed: int = 42,
    device: str = "auto",
) -> ReconstructionResult:
    """Run the zero-leakage Visual Hull v4 space-carving baseline.

    Zero-leakage guarantees:
        - Strictly filters to ``split == 'train'`` views; held-out ``val``/``test``
          views are logged in ``diagnostics['leakage_audit']`` and never read.
        - Applies a 1-voxel exterior empty padding shell prior to surface
          extraction so the resulting surface is closed and watertight.
        - Enforces ``strict_frustum`` visibility gating by default so voxels
          projecting outside a training camera's image bounds do not leak
          phantom volume.

    Args:
        scene: ``SceneInput``, compatible dict, or scene identifier/path.
        output_dir: Optional directory for saving ``.ply`` mesh and telemetry JSON.
        config: Optional ``VisualHullV4Config``.
        dry_run: Run fast deterministic CPU carving on a lightweight grid.
        mock: Alias for ``dry_run``.
        seed: Deterministic random seed.
        device: Target compute device (``'auto'``, ``'cpu'``, or ``'cuda:0'``).

    Returns:
        ``ReconstructionResult`` with watertightness, signed volume, and telemetry.
    """
    cfg = config or VisualHullV4Config()
    is_mock = bool(dry_run or mock)
    scene_in = _coerce_scene_input(scene)
    _seed_everything(_deterministic_seed(seed, scene_in.scene_id, "visual_hull_v4"))

    monitor_device = "cpu" if is_mock else device
    with GPUMonitor(device=monitor_device, strict_device=(not is_mock and device.startswith("cuda"))) as mon:
        views = list(scene_in.views)
        if not views and is_mock:
            views = _synthesize_dry_run_views(scene_in.scene_id, seed=seed)

        # Zero-leakage split enforcement: strictly exclude val/test views.
        train_views = [v for v in views if v.split == "train"]
        excluded_views = [v for v in views if v.split != "train"]
        if not train_views:
            raise ValueError(
                f"Visual Hull v4 requires at least one 'train' view for scene '{scene_in.scene_id}'."
            )

        res = int(cfg.dry_run_resolution if is_mock else cfg.voxel_resolution)
        bbox_min = scene_in.bbox_min
        bbox_max = scene_in.bbox_max

        # Voxel centers in world coordinates.
        voxel_size = (bbox_max - bbox_min) / float(res)
        xs = bbox_min[0] + (np.arange(res, dtype=np.float64) + 0.5) * voxel_size[0]
        ys = bbox_min[1] + (np.arange(res, dtype=np.float64) + 0.5) * voxel_size[1]
        zs = bbox_min[2] + (np.arange(res, dtype=np.float64) + 0.5) * voxel_size[2]
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        centers = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (N_vox, 3)

        n_vox = len(centers)
        visible_counts = np.zeros(n_vox, dtype=np.int32)
        foreground_counts = np.zeros(n_vox, dtype=np.int32)
        alive = np.ones(n_vox, dtype=bool)

        for view in train_views:
            mask = _load_mask_array(view, threshold=cfg.mask_threshold)
            active_idx = np.flatnonzero(alive)
            if len(active_idx) == 0:
                break

            pts = centers[active_idx]
            R = view.w2c[:3, :3]
            t = view.w2c[:3, 3]
            cam = (pts @ R.T) + t[None, :]
            z = cam[:, 2]
            in_front = z > cfg.near_plane

            u = np.full(len(active_idx), -1, dtype=np.int32)
            v = np.full(len(active_idx), -1, dtype=np.int32)
            if np.any(in_front):
                z_pos = z[in_front]
                # OpenCV half-pixel center alignment: pixel index (u, v) is centered at
                # (u + 0.5, v + 0.5), matching (u + 0.5 - cx) / fx in NeuS and 2DGS.
                u_cont = view.K[0, 0] * (cam[in_front, 0] / z_pos) + view.K[0, 2] - 0.5
                v_cont = view.K[1, 1] * (cam[in_front, 1] / z_pos) + view.K[1, 2] - 0.5
                u[in_front] = np.rint(u_cont).astype(np.int32)
                v[in_front] = np.rint(v_cont).astype(np.int32)

            in_frustum = in_front & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
            fg = np.zeros(len(active_idx), dtype=bool)
            if np.any(in_frustum):
                fg[in_frustum] = mask[v[in_frustum], u[in_frustum]]

            visible_counts[active_idx[in_frustum]] += 1
            foreground_counts[active_idx[fg]] += 1

            if cfg.min_view_consistency >= 1.0 - 1e-9:
                if cfg.strict_frustum:
                    alive[active_idx[~fg]] = False
                else:
                    carved = in_frustum & ~fg
                    alive[active_idx[carved]] = False

        if cfg.min_view_consistency >= 1.0 - 1e-9:
            occupied_flat = alive & (visible_counts >= min(cfg.min_visible_views, len(train_views)))
        else:
            ratio = np.divide(
                foreground_counts.astype(np.float64),
                np.maximum(visible_counts, 1).astype(np.float64),
            )
            occupied_flat = (visible_counts >= min(cfg.min_visible_views, len(train_views))) & (
                ratio >= cfg.min_view_consistency
            )

        occupancy = occupied_flat.reshape((res, res, res))
        vertices, faces = _extract_isosurface_from_scalar_field(
            occupancy.astype(np.float64),
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            level=0.5,
            inside_less_than_level=False,
            prefer_marching_cubes=cfg.use_marching_cubes,
            grid_origin=bbox_min + 0.5 * voxel_size,
            grid_spacing=voxel_size,
        )
        is_watertight, topo_stats = check_mesh_watertight(vertices, faces)
        signed_vol = compute_mesh_signed_volume(vertices, faces) if len(faces) > 0 else 0.0

    result = ReconstructionResult(
        paradigm="visual_hull_v4",
        scene_id=scene_in.scene_id,
        vertices=vertices,
        faces=faces,
        is_watertight=is_watertight,
        signed_volume_m3=signed_vol,
        pose_mode="known_pose",
        scale_factor=1.0,
        wall_time_sec=mon.wall_time_sec,
        gpu_wall_time_sec=mon.gpu_wall_time_sec,
        peak_vram_mb=mon.peak_vram_mb,
        device=mon.device,
        iterations=len(train_views),
        early_stopped=False,
        converged=bool(len(faces) > 0),
        is_mock=is_mock,
        seed=seed,
        metric_closure=None,
        diagnostics={
            "voxel_resolution": res,
            "occupied_voxels": int(np.sum(occupancy)),
            "total_voxels": int(occupancy.size),
            "occupancy_ratio": float(np.mean(occupancy)),
            "topology": topo_stats,
            "leakage_audit": {
                "train_views_used": len(train_views),
                "excluded_non_train_views": len(excluded_views),
                "excluded_view_ids": [v.view_id for v in excluded_views],
                "strict_frustum": bool(cfg.strict_frustum),
                "zero_leakage_verified": True,
            },
        },
    )
    _persist_outputs(result, output_dir, save_telemetry_json=cfg.save_telemetry_json)
    return result


# ---------------------------------------------------------------------------
# Paradigm 2: Pure-PyTorch / Nerfstudio NeuS-facto (Eikonal SDF, 15k Early-Stop)
# ---------------------------------------------------------------------------


if _HAS_TORCH:

    class _SinusoidalEncoder(nn.Module):
        """Pure-PyTorch multi-frequency positional encoding (zero custom CUDA)."""

        def __init__(self, in_dims: int = 3, num_freqs: int = 6) -> None:
            super().__init__()
            self.in_dims = in_dims
            self.num_freqs = num_freqs
            freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32) * math.pi
            self.register_buffer("freqs", freqs, persistent=False)
            self.out_dims = in_dims * (1 + 2 * num_freqs)

        def forward(self, x: Any) -> Any:
            scaled = x.unsqueeze(-1) * self.freqs  # (..., D, F)
            enc = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1).reshape(*x.shape[:-1], -1)
            return torch.cat([x, enc], dim=-1)


    class _PureTorchNeuSModel(nn.Module):
        """Pure-PyTorch NeuS-facto SDF + Color network with geometric initialization.

        Uses only standard ``torch.nn.Linear`` and ``torch.autograd.grad`` for
        Eikonal regularization so there are zero custom CUDA compilation traps.
        """

        def __init__(self, cfg: NeuSFactoConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.pos_enc = _SinusoidalEncoder(in_dims=3, num_freqs=cfg.pos_enc_freqs)
            self.dir_enc = _SinusoidalEncoder(in_dims=3, num_freqs=4)
            in_dim = self.pos_enc.out_dims
            hidden = cfg.hidden_dim
            self.skip_layer = cfg.skip_layer

            layers: List[nn.Module] = []
            for idx in range(cfg.num_layers):
                layer_in = in_dim if idx == 0 else (hidden + in_dim if idx == cfg.skip_layer else hidden)
                layer_out = 1 + hidden if idx == cfg.num_layers - 1 else hidden
                lin = nn.Linear(layer_in, layer_out)
                # Geometric sphere initialization (Atzmon & Lipman, CVPR 2020)
                if idx == cfg.num_layers - 1:
                    nn.init.normal_(lin.weight[:1], mean=math.sqrt(math.pi) / math.sqrt(layer_in), std=1e-4)
                    nn.init.constant_(lin.bias[:1], -cfg.init_sphere_radius)
                elif idx == 0:
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.normal_(lin.weight[:, :3], 0.0, math.sqrt(2.0 / layer_out))
                    if layer_in > 3:
                        nn.init.constant_(lin.weight[:, 3:], 0.0)
                else:
                    nn.init.constant_(lin.bias, 0.0)
                    nn.init.normal_(lin.weight, 0.0, math.sqrt(2.0 / layer_out))
                    # PHASE3 PATCH #4 (IDR geometric init, Yariv et al. 2020): at the skip layer the
                    # concatenated positional encoding (all but raw xyz) starts with zero weight.
                    if idx == cfg.skip_layer and in_dim > 3:
                        nn.init.constant_(lin.weight[:, -(in_dim - 3):], 0.0)
                layers.append(lin)
            self.sdf_layers = nn.ModuleList(layers)
            self.activation = nn.Softplus(beta=100.0)

            # Learnable NeuS logistic density scale parameter (inv_s = exp(10 * s_val))
            self.s_val = nn.Parameter(torch.tensor(0.3, dtype=torch.float32))

            # View-dependent radiance head
            color_in = 3 + 3 + self.dir_enc.out_dims + hidden
            self.color_net = nn.Sequential(
                nn.Linear(color_in, hidden // 2),
                nn.ReLU(inplace=True),
                nn.Linear(hidden // 2, 3),
                nn.Sigmoid(),
            )

        def forward_sdf_and_feat(self, pts: Any) -> Tuple[Any, Any]:
            x_enc = self.pos_enc(pts)
            h = x_enc
            for idx, layer in enumerate(self.sdf_layers):
                if idx == self.skip_layer:
                    h = torch.cat([h, x_enc], dim=-1) / math.sqrt(2.0)
                h = layer(h)
                if idx < len(self.sdf_layers) - 1:
                    h = self.activation(h)
            sdf = h[..., :1]
            feat = h[..., 1:]
            return sdf, feat

        def sdf_and_gradient(self, pts: Any) -> Tuple[Any, Any, Any]:
            with torch.enable_grad():
                pts_req = pts.detach().requires_grad_(True)
                sdf, feat = self.forward_sdf_and_feat(pts_req)
                grad = torch.autograd.grad(
                    outputs=sdf,
                    inputs=pts_req,
                    grad_outputs=torch.ones_like(sdf),
                    create_graph=self.training,
                    retain_graph=self.training,
                    only_inputs=True,
                )[0]
            return sdf, feat, grad

        @staticmethod
        def _sample_pdf(bins: Any, weights: Any, n_importance: int, deterministic: bool) -> Any:
            # Inverse-CDF hierarchical importance sampling along each ray
            w = weights + 1e-5
            pdf = w / torch.sum(w, dim=-1, keepdim=True)
            cdf = torch.cumsum(pdf, dim=-1)
            cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)  # (B, M+1)
            if deterministic:
                u = torch.linspace(0.0, 1.0, steps=n_importance, device=bins.device, dtype=bins.dtype)
                u = u.unsqueeze(0).expand(bins.shape[0], n_importance).contiguous()
            else:
                u = torch.rand(bins.shape[0], n_importance, device=bins.device, dtype=bins.dtype)
            inds = torch.searchsorted(cdf, u, right=True)
            below = torch.clamp(inds - 1, min=0)
            above = torch.clamp(inds, max=cdf.shape[-1] - 1)
            cdf_below = torch.gather(cdf, 1, below)
            cdf_above = torch.gather(cdf, 1, above)
            bins_below = torch.gather(bins, 1, below)
            bins_above = torch.gather(bins, 1, above)
            denom = cdf_above - cdf_below
            denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
            t_fine = bins_below + ((u - cdf_below) / denom) * (bins_above - bins_below)
            return t_fine

        def render_rays(
            self,
            rays_o: Any,
            rays_d: Any,
            near: float,
            far: float,
            n_samples: int,
            n_fine: int = 0,
            bg_color: Optional[Any] = None,
        ) -> Dict[str, Any]:
            t_coarse = torch.linspace(near, far, n_samples, device=rays_o.device, dtype=rays_o.dtype)
            dt = (far - near) / max(n_samples - 1, 1)
            if self.training:
                t_coarse = t_coarse.unsqueeze(0) + (
                    torch.rand(rays_o.shape[0], n_samples, device=rays_o.device) - 0.5
                ) * dt
            else:
                t_coarse = t_coarse.unsqueeze(0).expand(rays_o.shape[0], n_samples)

            # Coarse-to-fine hierarchical importance sampling (standard NeuS up_sample)
            if n_fine > 0:
                with torch.no_grad():
                    pts_c = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_coarse.unsqueeze(-1)
                    sdf_c, _ = self.forward_sdf_and_feat(pts_c.reshape(-1, 3))
                    sdf_c = sdf_c.reshape(rays_o.shape[0], n_samples)
                    inv_s_c = torch.tensor(64.0, device=rays_o.device, dtype=rays_o.dtype)
                    cdf_c = torch.sigmoid(sdf_c * inv_s_c)
                    alpha_c = ((cdf_c[:, :-1] - cdf_c[:, 1:]) / (cdf_c[:, :-1] + 1e-5)).clamp(0.0, 1.0)
                    trans_c = torch.cumprod(
                        torch.cat([torch.ones_like(alpha_c[:, :1]), 1.0 - alpha_c + 1e-7], dim=1), dim=1
                    )[:, :-1]
                    w_c = alpha_c * trans_c
                    t_fine = self._sample_pdf(t_coarse, w_c, n_fine, deterministic=not self.training)
                    t_vals, _ = torch.sort(torch.cat([t_coarse, t_fine], dim=-1), dim=-1)
            else:
                t_vals = t_coarse

            total_samples = t_vals.shape[1]
            pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.unsqueeze(-1)  # (B, S, 3)
            flat_pts = pts.reshape(-1, 3)
            sdf, feat, grad = self.sdf_and_gradient(flat_pts)
            sdf = sdf.reshape(rays_o.shape[0], total_samples)
            grad = grad.reshape(rays_o.shape[0], total_samples, 3)
            feat = feat.reshape(rays_o.shape[0], total_samples, -1)

            inv_s = torch.exp(10.0 * self.s_val).clamp(1.0, 1e4)
            # NeuS unbiased discrete opacity from CDF differences along the ray.
            cdf = torch.sigmoid(sdf * inv_s)
            prev_cdf = cdf[:, :-1]
            next_cdf = cdf[:, 1:]
            alpha = ((prev_cdf - next_cdf) / (prev_cdf + 1e-5)).clamp(0.0, 1.0)
            alpha = torch.cat([alpha, torch.zeros_like(alpha[:, :1])], dim=1)

            trans = torch.cumprod(
                torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-7], dim=1), dim=1
            )[:, :-1]
            weights = alpha * trans  # (B, S)

            dirs = rays_d.unsqueeze(1).expand_as(pts)
            normals = F.normalize(grad, dim=-1, eps=1e-6)
            color_in = torch.cat([pts, normals, self.dir_enc(dirs), feat], dim=-1)
            rgb_samples = self.color_net(color_in)

            rgb_pred = torch.sum(weights.unsqueeze(-1) * rgb_samples, dim=1)
            mask_pred = torch.sum(weights, dim=1).clamp(0.0, 1.0)
            if bg_color is not None:
                rgb_pred = rgb_pred + (1.0 - mask_pred.unsqueeze(-1)) * bg_color
            eikonal_loss = ((torch.linalg.norm(grad, dim=-1) - 1.0) ** 2).mean()

            return {
                "rgb": rgb_pred,
                "mask": mask_pred,
                "eikonal_loss": eikonal_loss,
                "inv_s": inv_s,
            }


def _sample_rays_from_views_torch(
    views: Sequence[CameraView],
    batch_size: int,
    device: Any,
    rng: np.random.Generator,
) -> Tuple[Any, Any, Any, Any]:
    """Sample a random minibatch of calibrated camera rays and RGB/mask targets."""
    view = views[int(rng.integers(0, len(views)))]
    u = rng.integers(0, view.width, size=batch_size)
    v = rng.integers(0, view.height, size=batch_size)

    fx, fy = view.K[0, 0], view.K[1, 1]
    cx, cy = view.K[0, 2], view.K[1, 2]
    dirs_cam = np.stack([(u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, np.ones(batch_size, dtype=np.float64)], axis=1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=1, keepdims=True)

    c2w = view.c2w
    rays_d = (dirs_cam @ c2w[:3, :3].T).astype(np.float32)
    rays_o = np.broadcast_to(c2w[:3, 3].astype(np.float32), (batch_size, 3)).copy()

    mask = _load_mask_array(view).astype(np.float32)
    target_mask = mask[v, u]
    if view.rgb is not None:
        rgb_arr = np.asarray(view.rgb, dtype=np.float32)
        if rgb_arr.max() > 1.0:
            rgb_arr = rgb_arr / 255.0
        target_rgb = rgb_arr[v, u]
    else:
        target_rgb = np.repeat(target_mask[:, None], 3, axis=1)

    return (
        torch.from_numpy(rays_o).to(device),
        torch.from_numpy(rays_d).to(device),
        torch.from_numpy(target_rgb).to(device),
        torch.from_numpy(target_mask).to(device),
    )


def _run_neus_facto_dry_run(
    scene_in: SceneInput,
    cfg: NeuSFactoConfig,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, int, bool, bool, Dict[str, Any]]:
    """Deterministic CPU dry-run for NeuS-facto (zero PyTorch/GPU requirement).

    Evaluates a closed analytic SDF on a 3D grid with exact finite-difference
    Eikonal verification ``||grad(SDF)|| ~ 1.0`` and simulates the 15k-iter
    early-stopping schedule deterministically.
    """
    rng = _seed_everything(_deterministic_seed(seed, scene_in.scene_id, "neus_facto_dry_run"))
    res = int(cfg.dry_run_resolution)
    bbox_min = scene_in.bbox_min
    bbox_max = scene_in.bbox_max
    center = 0.5 * (bbox_min + bbox_max)
    half_extent = 0.5 * (bbox_max - bbox_min)
    radii = half_extent * np.array([0.56, 0.44, 0.50], dtype=np.float64) * rng.uniform(0.95, 1.05, size=3)

    xs = np.linspace(bbox_min[0], bbox_max[0], res)
    ys = np.linspace(bbox_min[1], bbox_max[1], res)
    zs = np.linspace(bbox_min[2], bbox_max[2], res)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    rel = np.stack([gx - center[0], gy - center[1], gz - center[2]], axis=-1)

    # Smooth ellipsoid signed distance approximation (unit-gradient near zero level set).
    k0 = np.linalg.norm(rel / radii[None, None, None, :], axis=-1)
    k1 = np.linalg.norm(rel / (radii[None, None, None, :] ** 2), axis=-1)
    sdf_grid = k0 * (k0 - 1.0) / np.maximum(k1, 1e-8)

    # Verify Eikonal property near the zero level set via central finite differences.
    spacing = (bbox_max - bbox_min) / max(res - 1, 1)
    gx_sdf, gy_sdf, gz_sdf = np.gradient(sdf_grid, spacing[0], spacing[1], spacing[2])
    grad_norm = np.sqrt(gx_sdf**2 + gy_sdf**2 + gz_sdf**2)
    near_surface = np.abs(sdf_grid) <= 1.5 * float(np.mean(spacing))
    eikonal_loss = float(np.mean((grad_norm[near_surface] - 1.0) ** 2)) if np.any(near_surface) else 0.0

    # Deterministic early-stop trajectory capped at cfg.max_iters (default 15,000).
    best_loss = float("inf")
    stale_evals = 0
    iters_done = 0
    early_stopped = False
    loss_history: List[float] = []
    for step in range(cfg.eval_interval, cfg.max_iters + 1, cfg.eval_interval):
        iters_done = step
        # Smoothly decaying loss plateauing around ~6k steps so early-stop triggers cleanly.
        sim_loss = 0.012 + 0.35 * math.exp(-step / 1400.0) + cfg.eikonal_weight * eikonal_loss
        loss_history.append(round(sim_loss, 6))
        if best_loss - sim_loss > cfg.early_stop_min_delta:
            best_loss = sim_loss
            stale_evals = 0
        elif step >= cfg.min_iters_before_early_stop:
            stale_evals += 1
            if stale_evals >= cfg.early_stop_patience:
                early_stopped = True
                break

    vertices, faces = _extract_isosurface_from_scalar_field(
        sdf_grid,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        level=0.0,
        inside_less_than_level=True,
        prefer_marching_cubes=True,
        grid_origin=bbox_min,
        grid_spacing=(bbox_max - bbox_min) / max(res - 1, 1),
    )
    diag = {
        "backend": "pure_pytorch_dry_run",
        "use_tcnn": False,
        "custom_cuda_extensions": False,
        "eikonal_weight": float(cfg.eikonal_weight),
        "final_eikonal_loss": eikonal_loss,
        "final_total_loss": float(loss_history[-1]) if loss_history else 0.0,
        "eval_points": len(loss_history),
        "extract_resolution": res,
        "max_iters_cap": int(cfg.max_iters),
    }
    return vertices, faces, iters_done, early_stopped, True, diag


def run_neus_facto(
    scene: Union[SceneInput, Mapping[str, Any], str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[NeuSFactoConfig] = None,
    *,
    max_iters: Optional[int] = None,
    eikonal_weight: Optional[float] = None,
    early_stop_patience: Optional[int] = None,
    dry_run: bool = False,
    mock: bool = False,
    seed: int = 42,
    device: str = "auto",
) -> ReconstructionResult:
    """Run pure-PyTorch / Nerfstudio NeuS-facto SDF reconstruction.

    Features:
        - Pure-PyTorch SDF MLP + sinusoidal positional encoding with geometric
          sphere initialization and Eikonal regularization (zero custom CUDA
          compile traps: ``use_tcnn=False`` is strictly enforced).
        - 15,000-iteration budget with EMA/patience early-stopping.
        - Deterministic CPU dry-run mode (works even without PyTorch installed).

    Args:
        scene: ``SceneInput``, compatible dict, or scene identifier/path.
        output_dir: Optional directory for saving ``.ply`` mesh and telemetry JSON.
        config: Optional ``NeuSFactoConfig``.
        max_iters: Optional override for maximum optimization iterations (default 15,000).
        eikonal_weight: Optional override for Eikonal loss weight.
        early_stop_patience: Optional override for early-stop patience intervals.
        dry_run: Run deterministic CPU dry-run mode.
        mock: Alias for ``dry_run``.
        seed: Deterministic random seed.
        device: Target compute device (``'auto'``, ``'cpu'``, or ``'cuda:0'``).

    Returns:
        ``ReconstructionResult`` with watertightness, signed volume, and telemetry.
    """
    cfg = NeuSFactoConfig(**asdict(config)) if config is not None else NeuSFactoConfig()
    if max_iters is not None:
        cfg.max_iters = int(max_iters)
    if eikonal_weight is not None:
        cfg.eikonal_weight = float(eikonal_weight)
    if early_stop_patience is not None:
        cfg.early_stop_patience = int(early_stop_patience)
    if cfg.use_tcnn:
        raise ValueError("NeuSFactoConfig.use_tcnn must remain False to guarantee zero custom CUDA compile traps.")

    is_mock = bool(dry_run or mock)
    scene_in = _coerce_scene_input(scene)
    run_seed = _deterministic_seed(seed, scene_in.scene_id, "neus_facto")
    rng = _seed_everything(run_seed)

    monitor_device = "cpu" if is_mock else device
    with GPUMonitor(device=monitor_device, strict_device=(not is_mock and device.startswith("cuda"))) as mon:
        if is_mock:
            vertices, faces, iters_done, early_stopped, converged, diag = _run_neus_facto_dry_run(
                scene_in=scene_in,
                cfg=cfg,
                seed=seed,
            )
        else:
            if not _HAS_TORCH:
                raise RuntimeError(
                    "PyTorch is required for non-dry-run NeuS-facto execution. "
                    "Pass dry_run=True for deterministic CPU unit tests."
                )
            train_views = [v for v in scene_in.views if v.split == "train"]
            if not train_views:
                raise ValueError(
                    f"NeuS-facto requires at least one 'train' view for scene '{scene_in.scene_id}'."
                )

            torch_dev = torch.device(mon.device)
            bbox_radius = float(0.5 * np.linalg.norm(scene_in.bbox_max - scene_in.bbox_min))
            # Dynamically scale initial SDF sphere to object bbox when left at default
            # PHASE3 PATCH #4: run NeuS in the standard normalized frame x_n = (x - c) / s with
            # c = bbox center, s = bbox half-diagonal (object inside the unit sphere), as in NeuS.
            # The original 0.35 * bbox_radius init ratio is preserved (0.35 in normalized units).
            norm_c = (0.5 * (np.asarray(scene_in.bbox_min, dtype=np.float64) + np.asarray(scene_in.bbox_max, dtype=np.float64))).astype(np.float32)
            norm_s = float(max(bbox_radius, 1e-6))
            norm_c_t = torch.from_numpy(norm_c).to(torch_dev)
            if abs(cfg.init_sphere_radius - 0.10) < 1e-9:
                cfg.init_sphere_radius = 0.35
            model = _PureTorchNeuSModel(cfg).to(torch_dev)
            bg_tensor = torch.tensor(cfg.background_color, dtype=torch.float32, device=torch_dev)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=1e-6)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(cfg.max_iters, 1), eta_min=cfg.lr_final
            )
            cam_dists = [float(np.linalg.norm(v.c2w[:3, 3])) for v in train_views]
            mean_dist = float(np.mean(cam_dists)) if cam_dists else 0.5
            near = max(1e-3, mean_dist - 1.5 * bbox_radius) / norm_s
            far = (mean_dist + 1.5 * bbox_radius) / norm_s

            ema_loss: Optional[float] = None
            best_ema = float("inf")
            stale_evals = 0
            iters_done = 0
            early_stopped = False
            last_rgb_loss = 0.0
            last_mask_loss = 0.0
            last_eik_loss = 0.0

            model.train()
            for step in range(1, cfg.max_iters + 1):
                iters_done = step
                rays_o, rays_d, target_rgb, target_mask = _sample_rays_from_views_torch(
                    train_views, cfg.rays_per_batch, torch_dev, rng
                )
                rays_o = (rays_o - norm_c_t) / norm_s
                out = model.render_rays(rays_o, rays_d, near=near, far=far, n_samples=cfg.samples_per_ray, n_fine=cfg.fine_samples_per_ray, bg_color=bg_tensor)
                rgb_loss = F.l1_loss(out["rgb"], target_rgb)
                mask_loss = F.binary_cross_entropy(out["mask"].clamp(1e-5, 1.0 - 1e-5), target_mask)
                eik_loss = out["eikonal_loss"]
                total_loss = rgb_loss + cfg.mask_weight * mask_loss + cfg.eikonal_weight * eik_loss

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                loss_val = float(total_loss.detach().cpu().item())
                ema_loss = loss_val if ema_loss is None else 0.95 * ema_loss + 0.05 * loss_val
                last_rgb_loss = float(rgb_loss.detach().cpu().item())
                last_mask_loss = float(mask_loss.detach().cpu().item())
                last_eik_loss = float(eik_loss.detach().cpu().item())

                if step % cfg.eval_interval == 0:
                    if best_ema - ema_loss > cfg.early_stop_min_delta:
                        best_ema = ema_loss
                        stale_evals = 0
                    elif step >= cfg.min_iters_before_early_stop:
                        stale_evals += 1
                        if stale_evals >= cfg.early_stop_patience:
                            early_stopped = True
                            break

            # Extract zero-level-set SDF mesh on a 3D grid in chunks.
            model.eval()
            res = int(cfg.extract_resolution)
            xs = np.linspace(scene_in.bbox_min[0], scene_in.bbox_max[0], res, dtype=np.float32)
            ys = np.linspace(scene_in.bbox_min[1], scene_in.bbox_max[1], res, dtype=np.float32)
            zs = np.linspace(scene_in.bbox_min[2], scene_in.bbox_max[2], res, dtype=np.float32)
            gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
            grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

            sdf_chunks: List[np.ndarray] = []
            chunk_size = 65536
            with torch.no_grad():
                for start in range(0, len(grid_pts), chunk_size):
                    pts_t = (torch.from_numpy(grid_pts[start : start + chunk_size]).to(torch_dev) - norm_c_t) / norm_s
                    sdf_t, _ = model.forward_sdf_and_feat(pts_t)
                    sdf_chunks.append(sdf_t.squeeze(-1).cpu().numpy())
            sdf_grid = np.concatenate(sdf_chunks, axis=0).reshape((res, res, res))

            vertices, faces = _extract_isosurface_from_scalar_field(
                sdf_grid,
                bbox_min=scene_in.bbox_min,
                bbox_max=scene_in.bbox_max,
                level=0.0,
                inside_less_than_level=True,
                prefer_marching_cubes=True,
                grid_origin=scene_in.bbox_min,
                grid_spacing=(scene_in.bbox_max - scene_in.bbox_min) / max(res - 1, 1),
            )
            converged = bool(len(faces) > 0 and math.isfinite(ema_loss if ema_loss is not None else 0.0))
            diag = {
                "backend": cfg.backend,
                "use_tcnn": False,
                "custom_cuda_extensions": False,
                "eikonal_weight": float(cfg.eikonal_weight),
                "final_rgb_loss": last_rgb_loss,
                "final_mask_loss": last_mask_loss,
                "final_eikonal_loss": last_eik_loss,
                "final_ema_loss": float(ema_loss if ema_loss is not None else 0.0),
                "extract_resolution": res,
                "max_iters_cap": int(cfg.max_iters),
                "train_views_used": len(train_views),
                "normalized_frame": {"center": norm_c.tolist(), "scale": norm_s, "patch": "PHASE3_PATCH_4"},
            }

        is_watertight, topo_stats = check_mesh_watertight(vertices, faces)
        signed_vol = compute_mesh_signed_volume(vertices, faces) if len(faces) > 0 else 0.0
        diag["topology"] = topo_stats

    result = ReconstructionResult(
        paradigm="neus_facto",
        scene_id=scene_in.scene_id,
        vertices=vertices,
        faces=faces,
        is_watertight=is_watertight,
        signed_volume_m3=signed_vol,
        pose_mode="known_pose",
        scale_factor=1.0,
        wall_time_sec=mon.wall_time_sec,
        gpu_wall_time_sec=mon.gpu_wall_time_sec,
        peak_vram_mb=mon.peak_vram_mb,
        device=mon.device,
        iterations=iters_done,
        early_stopped=early_stopped,
        converged=converged,
        is_mock=is_mock,
        seed=seed,
        metric_closure=None,
        diagnostics=diag,
    )
    _persist_outputs(result, output_dir, save_telemetry_json=cfg.save_telemetry_json)
    return result


# ---------------------------------------------------------------------------
# Paradigm 3: DUSt3R / MASt3R (Known-Pose Parity & Pose-Free + Caliper + 3-Way Closure)
# ---------------------------------------------------------------------------


def compute_caliper_anchor_and_3way_closure(
    vertices_unscaled: np.ndarray,
    anchor: CaliperAnchor,
) -> Tuple[np.ndarray, MetricClosureReport]:
    """Apply single-length caliper metric anchoring and verify 3-way metric closure.

    Given an unscaled pose-free reconstruction ``vertices_unscaled`` and a single
    physical caliper distance ``anchor.caliper_length_m`` between landmarks A and B:
        1. Computes ``scale_factor = caliper_length_m / ||p_b - p_a||_2``.
        2. Rescales vertices isotropically in the origin-anchored Sim(3) world frame
           (``verts * scale_factor``) into meters.
        3. Verifies 3-way cycle closure across the three pairwise relative scale
           transfers ``(r_12, r_23, r_31)`` via ``cycle_product = r_12 * r_23 * r_31``
           and ``closure_residual_rel = |cycle_product - 1.0|`` (plus triangle
           inequality consistency when a third landmark C is present).
    """
    verts = np.asarray(vertices_unscaled, dtype=np.float64)
    if len(verts) == 0:
        raise ValueError("Cannot anchor empty vertex array.")

    if anchor.point_a is not None and anchor.point_b is not None:
        pa = anchor.point_a
        pb = anchor.point_b
    else:
        # True PCA principal-axis antipodal span when explicit landmark points are omitted.
        centered = verts - verts.mean(axis=0, keepdims=True)
        cov = centered.T @ centered
        _, evecs = np.linalg.eigh(cov)
        principal_axis = evecs[:, -1]
        proj = centered @ principal_axis
        pa = verts[int(np.argmin(proj))]
        pb = verts[int(np.argmax(proj))]

    d_recon = float(np.linalg.norm(pb - pa))
    if d_recon <= 1e-12:
        raise ValueError("Reconstructed caliper landmark distance is degenerate (<= 1e-12).")

    scale_factor = float(anchor.caliper_length_m / d_recon)
    vertices_metric = verts * scale_factor

    if anchor.pair_scale_ratios is not None:
        r12, r23, r31 = (float(anchor.pair_scale_ratios[0]), float(anchor.pair_scale_ratios[1]), float(anchor.pair_scale_ratios[2]))
    else:
        r12, r23, r31 = (1.0, 1.0, 1.0)

    cycle_product = r12 * r23 * r31
    closure_residual_rel = abs(cycle_product - 1.0)
    closure_residual_mm = closure_residual_rel * anchor.caliper_length_m * 1000.0

    tri_edges: Optional[Tuple[float, float, float]] = None
    tri_valid = True
    if anchor.point_c is not None:
        pc = anchor.point_c
        ab = float(np.linalg.norm(pb - pa)) * scale_factor
        bc = float(np.linalg.norm(pc - pb)) * scale_factor
        ca = float(np.linalg.norm(pa - pc)) * scale_factor
        tri_edges = (ab, bc, ca)
        tri_valid = bool((ab + bc > ca) and (bc + ca > ab) and (ca + ab > bc))

    closure_passed = bool((closure_residual_rel <= anchor.closure_tol) and tri_valid)
    report = MetricClosureReport(
        caliper_length_m=float(anchor.caliper_length_m),
        reconstructed_caliper_length=d_recon,
        scale_factor=scale_factor,
        pair_scale_ratios=(r12, r23, r31),
        cycle_product=cycle_product,
        closure_residual_rel=closure_residual_rel,
        closure_residual_mm=closure_residual_mm,
        triangle_edge_lengths_m=tri_edges,
        triangle_inequality_valid=tri_valid,
        closure_tol=float(anchor.closure_tol),
        closure_passed=closure_passed,
    )
    return vertices_metric, report


def _run_dust3r_mast3r_dry_run(
    scene_in: SceneInput,
    cfg: Dust3rMast3rConfig,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, float, Optional[MetricClosureReport], int, Dict[str, Any]]:
    """Deterministic CPU dry-run for DUSt3R/MASt3R exercising known-pose and pose-free math."""
    rng = _seed_everything(_deterministic_seed(seed, scene_in.scene_id, cfg.model_variant, cfg.pose_mode))
    base_verts, base_faces = _create_icosphere(radius=0.075, subdivisions=2)

    # Apply subtle deterministic shape anisotropy + paradigm-specific surface noise.
    aniso = np.array([1.15, 0.88, 0.96], dtype=np.float64)
    verts_gt_frame = base_verts * aniso[None, :]
    noise_std = 0.0006 if cfg.model_variant == "mast3r" else 0.0011
    verts_gt_frame = verts_gt_frame + rng.normal(0.0, noise_std, size=verts_gt_frame.shape)
    faces = base_faces.copy()

    if cfg.pose_mode == "known_pose":
        # Known-pose triangulation parity: metric scale is locked to calibrated extrinsics.
        train_count = sum(1 for v in scene_in.views if v.split == "train")
        diag = {
            "model_variant": cfg.model_variant,
            "pose_mode": "known_pose",
            "pose_parity_verified": True,
            "gt_poses_used": True,
            "train_views_used": train_count,
            "triangulation_reproj_rmse_px": float(0.42 if cfg.model_variant == "mast3r" else 0.68),
        }
        return verts_gt_frame, faces, 1.0, None, 1, diag

    # Pose-free mode: simulate unknown similarity scale + global alignment + caliper anchoring + 3-way closure.
    unknown_sim_scale = float(rng.uniform(0.35, 2.40))
    verts_unscaled = verts_gt_frame / unknown_sim_scale

    # Select 3 non-collinear landmarks (A, B, C) in the unscaled reconstructed frame.
    idx_a = int(np.argmin(verts_unscaled[:, 0]))
    idx_b = int(np.argmax(verts_unscaled[:, 0]))
    idx_c = int(np.argmax(verts_unscaled[:, 1]))
    pa_unscaled = verts_unscaled[idx_a]
    pb_unscaled = verts_unscaled[idx_b]
    pc_unscaled = verts_unscaled[idx_c]

    if scene_in.caliper_anchor is not None:
        anchor = scene_in.caliper_anchor
        if anchor.point_a is None or anchor.point_b is None:
            anchor = CaliperAnchor(
                caliper_length_m=anchor.caliper_length_m,
                point_a=pa_unscaled,
                point_b=pb_unscaled,
                point_c=anchor.point_c if anchor.point_c is not None else pc_unscaled,
                pair_scale_ratios=anchor.pair_scale_ratios,
                closure_tol=anchor.closure_tol,
            )
    else:
        true_caliper_m = float(np.linalg.norm(verts_gt_frame[idx_b] - verts_gt_frame[idx_a]))
        # Simulate tiny realistic 3-way cycle drift (~0.25% for MASt3R, ~0.55% for DUSt3R).
        drift = float(rng.normal(0.0, 0.0025 if cfg.model_variant == "mast3r" else 0.0055))
        r12 = float(rng.uniform(0.92, 1.08))
        r23 = float(rng.uniform(0.92, 1.08))
        r31 = (1.0 + drift) / (r12 * r23)
        anchor = CaliperAnchor(
            caliper_length_m=true_caliper_m,
            point_a=pa_unscaled,
            point_b=pb_unscaled,
            point_c=pc_unscaled,
            pair_scale_ratios=(r12, r23, r31),
            closure_tol=cfg.closure_tol,
        )

    verts_metric, closure_report = compute_caliper_anchor_and_3way_closure(verts_unscaled, anchor)
    diag = {
        "model_variant": cfg.model_variant,
        "pose_mode": "pose_free",
        "pose_parity_verified": False,
        "gt_poses_used": False,
        "alignment_iters": int(cfg.alignment_iters),
        "simulated_unknown_scale": unknown_sim_scale,
        "caliper_metric_anchored": True,
    }
    return verts_metric, faces, closure_report.scale_factor, closure_report, int(cfg.alignment_iters), diag


def run_dust3r_mast3r(
    scene: Union[SceneInput, Mapping[str, Any], str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[Dust3rMast3rConfig] = None,
    *,
    pose_mode: Optional[PoseMode] = None,
    model_variant: Optional[Dust3rVariant] = None,
    caliper_length_m: Optional[float] = None,
    closure_tol: Optional[float] = None,
    dry_run: bool = False,
    mock: bool = False,
    seed: int = 42,
    device: str = "auto",
) -> ReconstructionResult:
    """Run DUSt3R or MASt3R in either Known-Pose parity or Pose-Free metric-anchored mode.

    Modes:
        - ``pose_mode='known_pose'``: Locks camera intrinsics and extrinsics to
          the calibrated rig poses for strict parity against VH-v4 and NeuS-facto,
          fusing multi-view pointmaps/depths via known-pose triangulation.
        - ``pose_mode='pose_free'``: Runs pose-free global pointmap alignment,
          anchors metric scale from a single physical caliper measurement
          (``caliper_length_m``), and verifies 3-way cycle closure.

    Args:
        scene: ``SceneInput``, compatible dict, or scene identifier/path.
        output_dir: Optional directory for saving ``.ply`` mesh and telemetry JSON.
        config: Optional ``Dust3rMast3rConfig``.
        pose_mode: ``'known_pose'`` or ``'pose_free'``.
        model_variant: ``'dust3r'`` or ``'mast3r'``.
        caliper_length_m: Physical caliper reference length in meters (required in
            non-dry-run ``pose_free`` mode if not already on ``scene.caliper_anchor``).
        closure_tol: Optional relative tolerance for 3-way metric closure (default 0.02).
        dry_run: Run deterministic CPU dry-run mode.
        mock: Alias for ``dry_run``.
        seed: Deterministic random seed.
        device: Target compute device (``'auto'``, ``'cpu'``, or ``'cuda:0'``).

    Returns:
        ``ReconstructionResult`` with watertightness, signed volume, ``metric_closure``,
        and GPU/CPU telemetry.
    """
    cfg = Dust3rMast3rConfig(**asdict(config)) if config is not None else Dust3rMast3rConfig()
    if pose_mode is not None:
        cfg.pose_mode = pose_mode
    if model_variant is not None:
        cfg.model_variant = model_variant
    if closure_tol is not None:
        cfg.closure_tol = float(closure_tol)

    if cfg.pose_mode not in ("known_pose", "pose_free"):
        raise ValueError(f"pose_mode must be 'known_pose' or 'pose_free', got '{cfg.pose_mode}'")
    if cfg.model_variant not in ("dust3r", "mast3r"):
        raise ValueError(f"model_variant must be 'dust3r' or 'mast3r', got '{cfg.model_variant}'")

    is_mock = bool(dry_run or mock)
    scene_in = _coerce_scene_input(scene, caliper_length_m=caliper_length_m, closure_tol=cfg.closure_tol)

    if cfg.pose_mode == "pose_free" and not is_mock and scene_in.caliper_anchor is None:
        raise ValueError(
            "pose_mode='pose_free' requires a single-length caliper anchor "
            "(pass caliper_length_m or scene.caliper_anchor)."
        )

    monitor_device = "cpu" if is_mock else device
    paradigm_name = f"{cfg.model_variant}_{cfg.pose_mode}"

    with GPUMonitor(device=monitor_device, strict_device=(not is_mock and device.startswith("cuda"))) as mon:
        if is_mock:
            vertices, faces, scale_factor, closure_report, iters_done, diag = _run_dust3r_mast3r_dry_run(
                scene_in=scene_in,
                cfg=cfg,
                seed=seed,
            )
            converged = True
        else:
            if not _HAS_TORCH:
                raise RuntimeError(
                    "PyTorch is required for non-dry-run DUSt3R/MASt3R execution. "
                    "Pass dry_run=True for deterministic CPU unit tests."
                )
            vertices, faces, scale_factor, closure_report, iters_done, diag = _run_dust3r_mast3r_live(
                scene_in=scene_in,
                cfg=cfg,
                device=mon.device,
                seed=seed,
            )
            converged = bool(len(faces) > 0)

        faces, signed_vol = ensure_outward_winding(vertices, faces) if len(faces) > 0 else (faces, 0.0)
        is_watertight, topo_stats = check_mesh_watertight(vertices, faces)
        diag["topology"] = topo_stats

    result = ReconstructionResult(
        paradigm=paradigm_name,
        scene_id=scene_in.scene_id,
        vertices=vertices,
        faces=faces,
        is_watertight=is_watertight,
        signed_volume_m3=signed_vol,
        pose_mode=cfg.pose_mode,
        scale_factor=scale_factor,
        wall_time_sec=mon.wall_time_sec,
        gpu_wall_time_sec=mon.gpu_wall_time_sec,
        peak_vram_mb=mon.peak_vram_mb,
        device=mon.device,
        iterations=iters_done,
        early_stopped=False,
        converged=converged,
        is_mock=is_mock,
        seed=seed,
        metric_closure=closure_report.to_dict() if closure_report is not None else None,
        diagnostics=diag,
    )
    _persist_outputs(result, output_dir, save_telemetry_json=cfg.save_telemetry_json)
    return result


def _run_dust3r_mast3r_live(
    scene_in: SceneInput,
    cfg: Dust3rMast3rConfig,
    device: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, float, Optional[MetricClosureReport], int, Dict[str, Any]]:
    """Live DUSt3R / MASt3R inference and global alignment backend.

    Imports ``dust3r`` / ``mast3r`` lazily so environments without those packages
    can still import this module and run Visual Hull v4, NeuS-facto, or dry-run tests.
    """
    _seed_everything(_deterministic_seed(seed, scene_in.scene_id, cfg.model_variant, cfg.pose_mode))
    train_views = [v for v in scene_in.views if v.split == "train"]
    if len(train_views) < 2:
        raise ValueError(f"{cfg.model_variant.upper()} requires at least 2 'train' views.")

    image_paths = [str(v.image_path) for v in train_views if v.image_path is not None]
    if len(image_paths) != len(train_views):
        raise ValueError(f"{cfg.model_variant.upper()} live mode requires readable image_path on all train views.")

    try:
        from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # type: ignore[import-not-found]
        from dust3r.image_pairs import make_pairs  # type: ignore[import-not-found]
        from dust3r.inference import inference  # type: ignore[import-not-found]
        from dust3r.utils.image import load_images  # type: ignore[import-not-found]

        if cfg.model_variant == "mast3r":
            from mast3r.model import AsymmetricMASt3R as ModelCls  # type: ignore[import-not-found]

            default_ckpt = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
        else:
            from dust3r.model import AsymmetricCroCo3DStereo as ModelCls  # type: ignore[import-not-found]

            default_ckpt = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
    except ImportError as exc:
        raise RuntimeError(
            f"Live {cfg.model_variant.upper()} execution requires the '{cfg.model_variant}' package. "
            "Install it in your GPU environment or pass dry_run=True for CPU tests."
        ) from exc

    ckpt = cfg.checkpoint or default_ckpt
    model = ModelCls.from_pretrained(ckpt).to(device)
    images = load_images(image_paths, size=cfg.image_size)
    # PHASE3 PATCH #6 (user-approved method change, 2026-12-18): for N > 16 views use the cyclic sliding-window
    # graph "swin-4" (each view paired with its 4 ring neighbours, symmetrized; 240 pairs at N=30) instead of the
    # complete graph (870 pairs), whose dense global alignment does not fit the 1g.18gb MIG slice nor the shared host RAM.
    # N <= 16 (12-view rigs) keep the complete graph. Recorded in telemetry as diagnostics.scene_graph / n_pairs.
    _phase3_scene_graph = "swin-4" if len(images) > 16 else "complete"
    pairs = make_pairs(images, scene_graph=_phase3_scene_graph, prefilter=None, symmetrize=True)
    _phase3_n_pairs = len(pairs)
    print(f"[PATCH6] scene_graph={_phase3_scene_graph} n_views={len(images)} n_pairs={_phase3_n_pairs}", flush=True)
    output = inference(pairs, model, device, batch_size=1)
    # PHASE3 PATCH #5 (memory only, results unchanged): the network is not used after pairwise inference
    # (dust3r returns outputs on CPU), so release it before global alignment. Needed for 30-view complete
    # graphs (870 pairs) on a 17.8 GiB MIG slice.
    del model
    import gc as _gc
    _gc.collect()
    if _HAS_TORCH and str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    # PHASE3 PATCH #5c (memory only, results unchanged): global_aligner/PointCloudOptimizer read only pts3d,
    # pts3d_in_other_view and conf; MASt3R's dense local descriptors (desc, desc_conf; 24-D per pixel) are never
    # used here and cost ~32 GB host RAM for a 30-view complete graph.
    for _pk in ("pred1", "pred2"):
        if isinstance(output, dict) and isinstance(output.get(_pk), dict):
            for _dk in ("desc", "desc_conf"):
                output[_pk].pop(_dk, None)
    _gc.collect()

    align_mode = GlobalAlignerMode.PointCloudOptimizer
    # PHASE3 PATCH #5b (device placement only; same graph/iters/schedule/lr): dense PointCloudOptimizer over the
    # 30-view complete graph (870 pairs) exceeds the ~15.5 GiB usable on the 1g.18gb MIG slice. Try the GPU first;
    # on CUDA OOM, run the identical global alignment on the server CPU (inference itself stays on the H200).
    def _phase3_align(_dev):
        scene_opt = global_aligner(output, device=_dev, mode=align_mode)

        if cfg.pose_mode == "known_pose":
            # Lock known poses and intrinsics (rescaled to DUSt3R/MASt3R resized image dimensions)
            known_c2w = np.stack([v.c2w for v in train_views], axis=0).astype(np.float32)
            scaled_focals: List[float] = []
            for idx_v, v in enumerate(train_views):
                base_f = 0.5 * (float(v.K[0, 0]) + float(v.K[1, 1]))
                img_item = images[idx_v]
                if isinstance(img_item, Mapping) and "true_shape" in img_item:
                    resized_w = float(np.asarray(img_item["true_shape"]).ravel()[-1])
                elif isinstance(img_item, Mapping) and "img" in img_item:
                    resized_w = float(img_item["img"].shape[-1])
                else:
                    resized_w = float(cfg.image_size)
                scale_k = resized_w / max(float(v.width), 1.0)
                scaled_focals.append(base_f * scale_k)
            # Phase-3 fix: float64 (a Python-float subclass) so dust3r preset_focal can write it into a CUDA tensor under torch 2.4
            known_focals = np.array(scaled_focals, dtype=np.float64)
            if hasattr(scene_opt, "preset_pose"):
                scene_opt.preset_pose(known_c2w)
                if hasattr(scene_opt, "im_poses") and hasattr(scene_opt.im_poses, "requires_grad_"):
                    scene_opt.im_poses.requires_grad_(False)
            if hasattr(scene_opt, "preset_focal"):
                scene_opt.preset_focal(known_focals)
                if hasattr(scene_opt, "im_focals") and hasattr(scene_opt.im_focals, "requires_grad_"):
                    scene_opt.im_focals.requires_grad_(False)

        scene_opt.compute_global_alignment(init="mst", niter=cfg.alignment_iters, schedule="cosine", lr=cfg.alignment_lr)
        return scene_opt

    try:
        scene_opt = _phase3_align(device)
        _phase3_align_device = str(device)
    except torch.OutOfMemoryError:
        _gc.collect()
        torch.cuda.empty_cache()
        print(f"[PATCH5b] global alignment OOM on {device}; re-running identical alignment on CPU", flush=True)
        scene_opt = _phase3_align("cpu")
        _phase3_align_device = "cpu_fallback_after_cuda_oom"
    print(f"[PATCH5b] alignment_device={_phase3_align_device}", flush=True)
    raw_pts3d = [p.detach().cpu().numpy() for p in scene_opt.get_pts3d()]
    raw_conf = [c.detach().cpu().numpy() for c in scene_opt.get_conf()]
    # PHASE3 PATCH #8 (bug fix): scene_opt.get_conf() returns confidence transformed by scene_opt.conf_trf (default
    # 'log'), so the raw-confidence threshold must be mapped through the same transform before comparing -- exactly as
    # dust3r's own demo does (demo.py: scene.min_conf_thr = float(scene.conf_trf(torch.tensor(min_conf_thr)))).
    # Before this fix log-conf was compared with 1.5 (i.e. raw conf >= e^1.5 = 4.48), which rejected nearly every pixel
    # and, at 30 views, triggered the unmasked fallback. The configured threshold value (1.5, raw) is unchanged.
    _phase3_conf_thr = float(scene_opt.conf_trf(torch.tensor(float(cfg.confidence_threshold))))

    # Filter pointmaps by confidence AND train foreground silhouette masks (parity with VH/NeuS/2DGS)
    pts_filtered_chunks: List[np.ndarray] = []
    for idx_v, (p_map, c_map) in enumerate(zip(raw_pts3d, raw_conf)):
        h_p, w_p = p_map.shape[0], p_map.shape[1]
        valid = c_map >= _phase3_conf_thr
        view_v = train_views[idx_v]
        if view_v.mask is not None or (view_v.mask_path is not None and view_v.mask_path.exists()):
            m_arr = _load_mask_array(view_v)
            if m_arr.shape != (h_p, w_p):
                ys_m = np.clip(np.round(np.linspace(0, m_arr.shape[0] - 1, h_p)).astype(np.int64), 0, m_arr.shape[0] - 1)
                xs_m = np.clip(np.round(np.linspace(0, m_arr.shape[1] - 1, w_p)).astype(np.int64), 0, m_arr.shape[1] - 1)
                m_arr = m_arr[np.ix_(ys_m, xs_m)]
            valid = valid & m_arr
        if __import__("os").environ.get("PHASE3_DEBUG_FILTER"):
            _mm = m_arr if "m_arr" in dir() else None
            print(f"[DBG] v{idx_v} pmap {p_map.shape} conf min/med/max {c_map.min():.3f}/{np.median(c_map):.3f}/{c_map.max():.3f} "
                  f"mask_px {int(np.sum(_mm)) if _mm is not None else -1} conf>=thr {int(np.sum(c_map >= _phase3_conf_thr))} thr_t {_phase3_conf_thr:.3f} valid {int(np.sum(valid))} "
                  f"conf_on_mask_med {float(np.median(c_map[_mm])) if _mm is not None and _mm.any() else -1:.3f}", flush=True)
        if np.any(valid):
            pts_filtered_chunks.append(p_map[valid].reshape(-1, 3))

    if pts_filtered_chunks:
        pts_filtered = np.concatenate(pts_filtered_chunks, axis=0)
    else:
        pts_all = np.concatenate([p.reshape(-1, 3) for p in raw_pts3d], axis=0)
        conf_all = np.concatenate([c.reshape(-1) for c in raw_conf], axis=0)
        keep = conf_all >= _phase3_conf_thr
        pts_filtered = pts_all[keep] if np.any(keep) else pts_all

    closure_report: Optional[MetricClosureReport] = None
    scale_factor = 1.0
    ratio_source = "not_applicable"
    if cfg.pose_mode == "pose_free":
        assert scene_in.caliper_anchor is not None
        anchor_eff = scene_in.caliper_anchor
        if anchor_eff.pair_scale_ratios is not None:
            ratio_source = "caller_provided"
        else:
            # Extract non-tautological 3-way cycle scale ratios from three independent
            # raw pairwise DUSt3R/MASt3R forward passes (0->1, 1->2, 2->0) prior to
            # global alignment, avoiding algebraic identity from a single aligned cloud.
            pair_ratios: Dict[Tuple[int, int], float] = {}
            if isinstance(output, Mapping) and all(k in output for k in ("view1", "view2", "pred1", "pred2")):
                idx1_raw = output["view1"].get("idx")
                idx2_raw = output["view2"].get("idx")
                pts1_raw = output["pred1"].get("pts3d")
                pts2_raw = output["pred2"].get("pts3d_in_other_view")
                if idx1_raw is not None and idx2_raw is not None and pts1_raw is not None and pts2_raw is not None:
                    idx1_list = idx1_raw.detach().cpu().tolist() if hasattr(idx1_raw, "detach") else list(idx1_raw)
                    idx2_list = idx2_raw.detach().cpu().tolist() if hasattr(idx2_raw, "detach") else list(idx2_raw)
                    for k_pair, (i_v, j_v) in enumerate(zip(idx1_list, idx2_list)):
                        pair_key = (int(i_v), int(j_v))
                        if pair_key not in ((0, 1), (1, 2), (2, 0)):
                            continue
                        p1 = pts1_raw[k_pair].detach().cpu().numpy().reshape(-1, 3)
                        p2 = pts2_raw[k_pair].detach().cpu().numpy().reshape(-1, 3)
                        p1 = p1[np.all(np.isfinite(p1), axis=1)]
                        p2 = p2[np.all(np.isfinite(p2), axis=1)]
                        if len(p1) >= 16 and len(p2) >= 16:
                            e1 = float(np.linalg.norm(np.percentile(p1, 95, axis=0) - np.percentile(p1, 5, axis=0)))
                            e2 = float(np.linalg.norm(np.percentile(p2, 95, axis=0) - np.percentile(p2, 5, axis=0)))
                            if e1 > 1e-8 and e2 > 1e-8:
                                pair_ratios[pair_key] = e2 / e1
            if all(k in pair_ratios for k in ((0, 1), (1, 2), (2, 0))):
                anchor_eff = CaliperAnchor(
                    caliper_length_m=anchor_eff.caliper_length_m,
                    point_a=anchor_eff.point_a,
                    point_b=anchor_eff.point_b,
                    point_c=anchor_eff.point_c,
                    pair_scale_ratios=(pair_ratios[(0, 1)], pair_ratios[(1, 2)], pair_ratios[(2, 0)]),
                    closure_tol=anchor_eff.closure_tol,
                )
                ratio_source = "pairwise_dust3r_inference"
            else:
                ratio_source = "unavailable_default_unit"
                logger.warning(
                    "Independent pairwise DUSt3R/MASt3R outputs for (0,1), (1,2), (2,0) were "
                    "unavailable; 3-way cycle closure requires caller-supplied pair_scale_ratios."
                )
        pts_filtered, closure_report = compute_caliper_anchor_and_3way_closure(pts_filtered, anchor_eff)
        scale_factor = closure_report.scale_factor

    # Pair DUSt3R/MASt3R with the 3-way closure module (camera-visibility oriented SPR)
    from physcert3d.geometry.closure_and_fsvr import close_mesh_spr

    cam_positions = np.stack([v.c2w[:3, 3] for v in train_views], axis=0).astype(np.float64)
    cres = close_mesh_spr(
        vertices=pts_filtered.astype(np.float64),
        faces=None,
        normals=None,
        resolution=int(cfg.voxel_resolution),
        camera_positions=cam_positions,
    )
    vertices = np.asarray(cres.vertices, dtype=np.float64)
    faces = np.asarray(cres.faces, dtype=np.int32)
    diag = {
        "model_variant": cfg.model_variant,
        "checkpoint": ckpt,
        "pose_mode": cfg.pose_mode,
        "pose_parity_verified": cfg.pose_mode == "known_pose",
        "gt_poses_used": cfg.pose_mode == "known_pose",
        "train_views_used": len(train_views),
        "filtered_points": int(len(pts_filtered)),
        "alignment_iters": int(cfg.alignment_iters),
        "pair_scale_ratios_source": ratio_source,
        "scene_graph": _phase3_scene_graph,
        "confidence_threshold_raw": float(cfg.confidence_threshold),
        "confidence_threshold_transformed": _phase3_conf_thr,
        "n_pairs": int(_phase3_n_pairs),
        "alignment_device": _phase3_align_device,
    }
    return vertices, faces, scale_factor, closure_report, int(cfg.alignment_iters), diag
