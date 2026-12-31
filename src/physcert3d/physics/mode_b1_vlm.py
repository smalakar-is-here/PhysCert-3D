"""Mode B1 VLM Semantic Density Estimator for PhysCert3D.

Implements the complete Mode B1 heterogeneous physical density estimation pipeline:
1. Multi-view part mask extraction interface (SAM2 wrapper on 6 canonical train views).
2. Structured VLM material-density query interface (Gemini Flash / OpenAI-compatible
   JSON schema returning material class, density in kg/m^3, and confidence, strictly
   decoupled from Track B ASM/MatWeb lookup tables).
3. Dirichlet-Categorical and confidence-weighted multi-view fusion computing per-part
   density means and cross-view dispersion ``sigma_vlm`` required by ``CRC-PhysRoute``.
4. Deterministic 128^3 voxel interior back-projection calling
   ``compute_voxel_heterogeneous_inertia``.
5. Offline deterministic simulator mode for CPU testing with zero API or GPU calls.
"""

from __future__ import annotations

import abc
import base64
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)

# Methodological guard: Mode B1 VLM density estimates are never looked up from
# Track B engineering tables (ASM / MatWeb), preventing data leakage into routing.
TRACK_B_TABLE_DECOUPLED: bool = True

CANONICAL_VIEW_NAMES: Tuple[str, ...] = (
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
)

# Coarse semantic taxonomy for Dirichlet-Categorical fusion only.
# Density values are predicted directly by the VLM, not mapped from ASM/MatWeb.
VLM_MATERIAL_CLASSES: Tuple[str, ...] = (
    "wood",
    "plastic",
    "aluminum",
    "steel",
    "copper_brass",
    "glass",
    "ceramic",
    "rubber",
    "foam",
    "fabric",
    "stone",
    "composite",
    "other",
)

DENSITY_MIN_KG_M3: float = 10.0
DENSITY_MAX_KG_M3: float = 25000.0

# Wide coarse physical plausibility bounds (kg/m^3) used ONLY as a hallucination
# sanity check (to inflate epistemic uncertainty when a VLM predicts an
# unphysical density for its own predicted material class). These are NOT
# Track B ASM/MatWeb point lookup tables; VLM density predictions are never
# replaced by table lookups (TRACK_B_TABLE_DECOUPLED remains True).
MATERIAL_DENSITY_PLAUSIBILITY_BOUNDS_KG_M3: Dict[str, Tuple[float, float]] = {
    "foam": (10.0, 450.0),
    "wood": (150.0, 1450.0),
    "fabric": (80.0, 1800.0),
    "plastic": (700.0, 2300.0),
    "rubber": (800.0, 2200.0),
    "composite": (900.0, 3500.0),
    "glass": (1800.0, 4500.0),
    "stone": (1600.0, 3800.0),
    "ceramic": (1500.0, 6500.0),
    "aluminum": (2000.0, 3500.0),
    "steel": (6500.0, 9200.0),
    "copper_brass": (7000.0, 10000.0),
    "other": (DENSITY_MIN_KG_M3, DENSITY_MAX_KG_M3),
}

# JSON Schema compatible with both Gemini Flash (`responseSchema`) and
# OpenAI-compatible `response_format={"type": "json_schema", ...}` APIs.
VLM_MATERIAL_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "material_class": {
            "type": "string",
            "enum": list(VLM_MATERIAL_CLASSES),
            "description": (
                "Coarse semantic material class inferred strictly from visual cues."
            ),
        },
        "density_kg_m3": {
            "type": "number",
            "minimum": DENSITY_MIN_KG_M3,
            "maximum": DENSITY_MAX_KG_M3,
            "description": (
                "Direct bulk material density estimate in kg/m^3 based on visual "
                "appearance and object part semantics."
            ),
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Calibrated epistemic confidence in [0, 1].",
        },
        "visual_cues": {
            "type": "string",
            "description": "Brief description of visual surface and geometry cues.",
        },
        "is_hollow_suspected": {
            "type": "boolean",
            "description": "Whether the part appears thin-walled or hollow.",
        },
    },
    "required": ["material_class", "density_kg_m3", "confidence"],
    "additionalProperties": False,
}

VLM_SYSTEM_PROMPT: str = (
    "You are a physical material perception assistant estimating bulk material "
    "properties of a segmented 3D object part from a single canonical view crop. "
    "Infer the material class, direct bulk density in kg/m^3, and calibrated "
    "confidence in [0, 1] strictly from visual cues (texture, specularity, color, "
    "grain, geometry, and functional context). Do not assume uniform density across "
    "the whole object and do not reference external engineering lookup tables. "
    "Respond strictly with valid JSON matching the required schema."
)


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraView:
    """Single calibrated camera view (OpenCV pinhole convention).

    World-to-camera projection follows ``p_cam = R @ p_world + t`` with
    ``+X`` right, ``+Y`` down, ``+Z`` forward into the scene.
    """

    view_id: str
    image: np.ndarray  # (H, W, 3) uint8 or float32 in [0, 1]
    intrinsics: np.ndarray  # (3, 3) float64
    extrinsics: np.ndarray  # (4, 4) float64 world-to-camera
    depth: Optional[np.ndarray] = None  # optional (H, W) float32/float64 meters
    part_label_map: Optional[np.ndarray] = None  # optional (H, W) int32 for simulation

    def __post_init__(self) -> None:
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError(
                f"CameraView.image must have shape (H, W, 3), got {self.image.shape}"
            )
        if self.intrinsics.shape != (3, 3):
            raise ValueError(
                f"CameraView.intrinsics must have shape (3, 3), got {self.intrinsics.shape}"
            )
        if self.extrinsics.shape != (4, 4):
            raise ValueError(
                f"CameraView.extrinsics must have shape (4, 4), got {self.extrinsics.shape}"
            )
        h, w = self.image.shape[:2]
        if self.depth is not None and self.depth.shape != (h, w):
            raise ValueError(
                f"CameraView.depth shape {self.depth.shape} does not match image {(h, w)}"
            )
        if self.part_label_map is not None and self.part_label_map.shape != (h, w):
            raise ValueError(
                f"CameraView.part_label_map shape {self.part_label_map.shape} "
                f"does not match image {(h, w)}"
            )

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    def image_uint8(self) -> np.ndarray:
        """Return an (H, W, 3) uint8 copy of the RGB image."""
        if self.image.dtype == np.uint8:
            return self.image
        arr = np.asarray(self.image, dtype=np.float64)
        if arr.max(initial=0.0) <= 1.0:
            arr = arr * 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


@dataclass(frozen=True)
class PartMask:
    """Segmented 2D part mask on a single canonical view."""

    part_id: int
    view_id: str
    mask: np.ndarray  # (H, W) bool
    bbox_xyxy: Tuple[int, int, int, int]
    area_px: int
    sam_score: float = 1.0
    label_hint: Optional[str] = None

    def __post_init__(self) -> None:
        if self.mask.ndim != 2 or self.mask.dtype != np.bool_:
            raise ValueError(
                f"PartMask.mask must be 2D bool, got shape={self.mask.shape}, dtype={self.mask.dtype}"
            )
        if self.area_px < 0:
            raise ValueError("PartMask.area_px must be non-negative")
        if not (0.0 <= self.sam_score <= 1.0):
            raise ValueError(f"PartMask.sam_score must be in [0, 1], got {self.sam_score}")


@dataclass(frozen=True)
class VLMObservation:
    """Structured VLM density and material observation for one (part, view) pair."""

    part_id: int
    view_id: str
    material_class: str
    density_kg_m3: float
    confidence: float
    visual_cues: str = ""
    is_hollow_suspected: bool = False
    mask_quality: float = 1.0
    provider: str = "unknown"
    model_name: str = "unknown"
    raw_response: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.material_class not in VLM_MATERIAL_CLASSES:
            raise ValueError(
                f"Unsupported material_class '{self.material_class}'; "
                f"expected one of {VLM_MATERIAL_CLASSES}"
            )
        if not (math.isfinite(self.density_kg_m3) and self.density_kg_m3 > 0.0):
            raise ValueError(
                f"density_kg_m3 must be finite and positive, got {self.density_kg_m3}"
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if not (0.0 <= self.mask_quality <= 1.0):
            raise ValueError(f"mask_quality must be in [0, 1], got {self.mask_quality}")


@dataclass(frozen=True)
class FusedPartDensity:
    """Dirichlet-Categorical and confidence-weighted multi-view fused density for a part."""

    part_id: int
    modal_material_class: str
    modal_class_prob: float
    density_mean_kg_m3: float
    cross_view_std_kg_m3: float
    epistemic_std_kg_m3: float
    sigma_vlm_kg_m3: float
    dirichlet_alpha: Dict[str, float]
    posterior_class_probs: Dict[str, float]
    normalized_entropy: float
    mean_confidence: float
    effective_sample_size: float
    num_views: int
    view_ids: Tuple[str, ...]
    observations: Tuple[VLMObservation, ...]
    hollow_suspected_fraction: float = 0.0
    is_hollow_suspected: bool = False
    plausibility_violation: bool = False
    plausibility_penalty_std_kg_m3: float = 0.0


@dataclass(frozen=True)
class VoxelInertiaResult:
    """Rigid-body inertial properties computed from a 3D heterogeneous voxel density grid."""

    mass_kg: float
    com: np.ndarray  # (3,) meters
    inertia_tensor: np.ndarray  # (3, 3) kg*m^2 about CoM
    principal_moments: np.ndarray  # (3,) ascending kg*m^2
    principal_axes: np.ndarray  # (3, 3) columns are unit eigenvectors
    volume_m3: float
    effective_density_kg_m3: float
    occupied_voxel_count: int


@dataclass(frozen=True)
class VoxelBackprojectionResult:
    """Deterministic 3D voxel back-projection output on a cubic grid (default 128^3)."""

    density_grid: np.ndarray  # (R, R, R) float32 kg/m^3
    part_id_grid: np.ndarray  # (R, R, R) int16 (-1 for empty)
    occupancy_grid: np.ndarray  # (R, R, R) bool
    voxel_size: float
    origin: np.ndarray  # (3,) float64 world min-corner
    surface_labeled_count: int
    interior_propagated_count: int
    fallback_filled_count: int
    part_voxel_counts: Dict[int, int]


@dataclass(frozen=True)
class ModeB1EstimationResult:
    """End-to-end Mode B1 VLM semantic density and inertial estimation output."""

    inertia: VoxelInertiaResult
    backprojection: VoxelBackprojectionResult
    part_estimates: Dict[int, FusedPartDensity]
    observations: Tuple[VLMObservation, ...]
    sigma_vlm: float  # Volume-weighted object-level density dispersion (kg/m^3)
    sigma_vlm_relative: float  # sigma_vlm / effective_density_kg_m3
    dirichlet_entropy: float  # Volume-weighted normalized Dirichlet entropy in [0, 1]
    mean_confidence: float
    decoupled_from_track_b: bool = TRACK_B_TABLE_DECOUPLED
    sigma_vlm_com_m: float = 0.0  # First-order Jacobian propagated CoM dispersion (m)
    sigma_vlm_com_norm: float = 0.0  # Dimensionless CoM dispersion (sigma_vlm_com_m / L) for CRC-PhysRoute
    characteristic_length_m: float = 0.0  # Occupied bounding-box diagonal L (m)
    hollow_suspected_part_ids: Tuple[int, ...] = ()
    hollow_volume_fraction: float = 0.0
    plausibility_flagged_part_ids: Tuple[int, ...] = ()
    is_dry_run: bool = False

    @property
    def mass_kg(self) -> float:
        return self.inertia.mass_kg

    @property
    def com(self) -> np.ndarray:
        return self.inertia.com

    @property
    def inertia_tensor(self) -> np.ndarray:
        return self.inertia.inertia_tensor

    def compute_shrunk_inertia(
        self,
        gamma: float,
        mode_a_density_kg_m3: float = 1000.0,
    ) -> VoxelInertiaResult:
        """Compute physically realizable shrunk inertia via convex density-field blending.

        Blends ``rho_gamma(x) = (1 - gamma) * mode_a_density_kg_m3 + gamma * rho_b1(x)``
        over occupied voxels, strictly preserving ``P_phys subset SPD(3)`` and
        exact CoM consistency with the blended density field.
        """
        return compute_shrunk_voxel_inertia(
            density_grid_b1=self.backprojection.density_grid,
            occupancy_grid=self.backprojection.occupancy_grid,
            voxel_size=self.backprojection.voxel_size,
            origin=self.backprojection.origin,
            gamma=gamma,
            mode_a_density_kg_m3=mode_a_density_kg_m3,
        )

    def routing_features(self) -> Dict[str, float]:
        """Return scalar uncertainty features consumed by ``CRC-PhysRoute``.

        Note: pass ``sigma_vlm_com_norm`` (dimensionless CoM dispersion normalized by L)
        to ``CRCPhysRouteCertifier.route_inference(..., sigma_vlm=...)`` so units match
        dimensionless ``delta_b1 = ||c_B1 - c_A||_2 / L`` and ``U_geom``.
        """
        return {
            "sigma_vlm": float(self.sigma_vlm),
            "sigma_vlm_relative": float(self.sigma_vlm_relative),
            "sigma_vlm_com_m": float(self.sigma_vlm_com_m),
            "sigma_vlm_com_norm": float(self.sigma_vlm_com_norm),
            "characteristic_length_m": float(self.characteristic_length_m),
            "dirichlet_entropy": float(self.dirichlet_entropy),
            "mean_confidence": float(self.mean_confidence),
            "hollow_volume_fraction": float(self.hollow_volume_fraction),
            "plausibility_flagged_count": float(len(self.plausibility_flagged_part_ids)),
            "is_dry_run": 1.0 if self.is_dry_run else 0.0,
            "num_parts": float(len(self.part_estimates)),
            "effective_density_kg_m3": float(self.inertia.effective_density_kg_m3),
        }


# ---------------------------------------------------------------------------
# Camera & Image Utilities
# ---------------------------------------------------------------------------


def _look_at_world_to_cam(
    eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray
) -> np.ndarray:
    """Build a right-handed OpenCV world-to-camera 4x4 matrix (+Z forward, +Y down)."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    norm_f = float(np.linalg.norm(forward))
    if norm_f < 1e-12:
        raise ValueError("Camera eye and target cannot coincide")
    z_axis = forward / norm_f

    up = np.asarray(up_hint, dtype=np.float64)
    # In OpenCV camera coordinates, +X is right = forward x up_world (or up_down x forward)
    x_axis = np.cross(z_axis, up)
    if float(np.linalg.norm(x_axis)) < 1e-8:
        alt_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis = np.cross(z_axis, alt_up)
    x_axis = x_axis / float(np.linalg.norm(x_axis))
    # +Y points down in image plane: y_axis = z_axis x x_axis
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / float(np.linalg.norm(y_axis))

    rot = np.stack([x_axis, y_axis, z_axis], axis=0)  # (3, 3)
    t = -rot @ np.asarray(eye, dtype=np.float64)
    ext = np.eye(4, dtype=np.float64)
    ext[:3, :3] = rot
    ext[:3, 3] = t
    return ext


def build_canonical_six_view_cameras(
    center: Sequence[float] = (0.0, 0.0, 0.0),
    distance: float = 0.6,
    image_size: Tuple[int, int] = (256, 256),
    fov_deg: float = 45.0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Construct deterministic intrinsics and extrinsics for the 6 canonical views.

    Returns a mapping ``view_id -> (intrinsics_3x3, extrinsics_4x4)`` for
    ``("front", "back", "left", "right", "top", "bottom")``.
    """
    h, w = image_size
    focal = 0.5 * float(min(h, w)) / math.tan(math.radians(fov_deg) * 0.5)
    intrinsics = np.array(
        [
            [focal, 0.0, (w - 1) * 0.5],
            [0.0, focal, (h - 1) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    c = np.asarray(center, dtype=np.float64)
    offsets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "front": (np.array([0.0, 0.0, distance]), np.array([0.0, 1.0, 0.0])),
        "back": (np.array([0.0, 0.0, -distance]), np.array([0.0, 1.0, 0.0])),
        "left": (np.array([-distance, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "right": (np.array([distance, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "top": (np.array([0.0, distance, 0.0]), np.array([0.0, 0.0, -1.0])),
        "bottom": (np.array([0.0, -distance, 0.0]), np.array([0.0, 0.0, 1.0])),
    }
    cameras: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in CANONICAL_VIEW_NAMES:
        offset, up = offsets[name]
        ext = _look_at_world_to_cam(c + offset, c, up)
        cameras[name] = (intrinsics.copy(), ext)
    return cameras


def extract_part_crop(
    image_uint8: np.ndarray,
    part_mask: PartMask,
    pad_ratio: float = 0.10,
    background_rgb: Tuple[int, int, int] = (245, 245, 245),
    mask_background: bool = True,
) -> np.ndarray:
    """Extract a deterministic padded RGB crop for a single segmented part mask."""
    h, w = image_uint8.shape[:2]
    x0, y0, x1, y1 = part_mask.bbox_xyxy
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))

    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(w - 1, x1 + pad_x)
    cy1 = min(h - 1, y1 + pad_y)

    crop = image_uint8[cy0 : cy1 + 1, cx0 : cx1 + 1].copy()
    if mask_background:
        local_mask = part_mask.mask[cy0 : cy1 + 1, cx0 : cx1 + 1]
        bg = np.asarray(background_rgb, dtype=np.uint8)
        crop[~local_mask] = bg
    return crop


def _encode_png_stdlib(rgb_uint8: np.ndarray) -> bytes:
    """Minimal deterministic pure-Python RGB PNG encoder using zlib + struct."""
    h, w, c = rgb_uint8.shape
    if c != 3 or rgb_uint8.dtype != np.uint8:
        raise ValueError("Expected (H, W, 3) uint8 RGB image")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw_rows = b"".join(b"\x00" + rgb_uint8[y].tobytes() for y in range(h))
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def encode_rgb_to_png_base64(rgb_uint8: np.ndarray) -> str:
    """Encode an (H, W, 3) uint8 RGB numpy array to base64 PNG string."""
    png_bytes = _encode_png_stdlib(rgb_uint8)
    return base64.b64encode(png_bytes).decode("ascii")


def _mask_bbox_xyxy(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


# ---------------------------------------------------------------------------
# 1. Multi-View Part Mask Extraction Interface (SAM2 Wrapper)
# ---------------------------------------------------------------------------


class PartMaskExtractor(abc.ABC):
    """Abstract interface for multi-view part mask extraction on canonical train views."""

    @abc.abstractmethod
    def extract_masks(self, views: Sequence[CameraView]) -> Dict[str, List[PartMask]]:
        """Extract part masks for each view, keyed by ``view.view_id``."""


@dataclass
class SAM2Config:
    """Configuration for the SAM2 automatic part mask extractor."""

    checkpoint_path: str = "checkpoints/sam2_hiera_large.pt"
    model_cfg: str = "sam2_hiera_l.yaml"
    device: str = "cuda"
    points_per_side: int = 32
    pred_iou_thresh: float = 0.86
    stability_score_thresh: float = 0.92
    min_mask_area_px: int = 256
    max_parts_per_view: int = 12
    iou_dedup_thresh: float = 0.85


class SAM2PartMaskExtractor(PartMaskExtractor):
    """Production SAM2 wrapper for extracting part masks across 6 canonical views.

    Uses lazy imports for ``torch`` and ``sam2`` so the module remains importable
    in lightweight CPU-only environments.
    """

    def __init__(
        self,
        config: Optional[SAM2Config] = None,
        mask_generator: Optional[Any] = None,
    ) -> None:
        self.config = config or SAM2Config()
        self._mask_generator = mask_generator

    def _ensure_generator(self) -> Any:
        if self._mask_generator is not None:
            return self._mask_generator
        try:
            sam2_build = importlib.import_module("sam2.build_sam")
            sam2_amg = importlib.import_module("sam2.automatic_mask_generator")
        except ImportError as exc:
            raise RuntimeError(
                "SAM2 is not installed in this environment. Install `sam2` and `torch` "
                "for live segmentation, or use `OfflineDeterministicMaskExtractor` for CPU testing."
            ) from exc

        model = sam2_build.build_sam2(
            self.config.model_cfg,
            self.config.checkpoint_path,
            device=self.config.device,
        )
        self._mask_generator = sam2_amg.SAM2AutomaticMaskGenerator(
            model=model,
            points_per_side=self.config.points_per_side,
            pred_iou_thresh=self.config.pred_iou_thresh,
            stability_score_thresh=self.config.stability_score_thresh,
            min_mask_region_area=self.config.min_mask_area_px,
        )
        return self._mask_generator

    def _deduplicate_and_filter(
        self, raw_anns: Sequence[Mapping[str, Any]], view_id: str
    ) -> List[PartMask]:
        """Deterministically filter, deduplicate, and rank SAM2 masks for one view."""
        # Sort deterministically by (predicted_iou, stability_score, area) descending
        ordered = sorted(
            raw_anns,
            key=lambda a: (
                float(a.get("predicted_iou", 0.0)),
                float(a.get("stability_score", 0.0)),
                int(a.get("area", 0)),
            ),
            reverse=True,
        )
        kept: List[PartMask] = []
        for ann in ordered:
            seg = np.asarray(ann["segmentation"], dtype=np.bool_)
            area = int(seg.sum())
            if area < self.config.min_mask_area_px:
                continue
            # Suppress near-duplicate overlapping masks
            is_dup = False
            for prev in kept:
                inter = int(np.logical_and(seg, prev.mask).sum())
                union = int(np.logical_or(seg, prev.mask).sum())
                if union > 0 and (inter / union) >= self.config.iou_dedup_thresh:
                    is_dup = True
                    break
            if is_dup:
                continue

            score = float(
                np.clip(
                    0.5 * float(ann.get("predicted_iou", 0.9))
                    + 0.5 * float(ann.get("stability_score", 0.9)),
                    0.0,
                    1.0,
                )
            )
            kept.append(
                PartMask(
                    part_id=len(kept),
                    view_id=view_id,
                    mask=seg,
                    bbox_xyxy=_mask_bbox_xyxy(seg),
                    area_px=area,
                    sam_score=score,
                )
            )
            if len(kept) >= self.config.max_parts_per_view:
                break
        return kept

    def extract_masks(self, views: Sequence[CameraView]) -> Dict[str, List[PartMask]]:
        """Run SAM2 across all provided canonical views and associate part IDs."""
        if not views:
            raise ValueError("views must be non-empty")
        generator = self._ensure_generator()
        per_view: Dict[str, List[PartMask]] = {}
        for view in sorted(views, key=lambda v: v.view_id):
            rgb = view.image_uint8()
            raw_anns = generator.generate(rgb)
            per_view[view.view_id] = self._deduplicate_and_filter(raw_anns, view.view_id)
        return associate_multiview_part_ids(views, per_view)


def associate_multiview_part_ids(
    views: Sequence[CameraView],
    per_view_masks: Mapping[str, Sequence[PartMask]],
    color_dist_thresh: float = 48.0,
) -> Dict[str, List[PartMask]]:
    """Deterministically unify per-view part IDs using mean RGB appearance prototypes.

    Note (prototype limitation): greedy mean-RGB matching does not enforce 3D
    epipolar or surface-voxel overlap consistency, so specular highlights or
    multi-material parts of similar color may merge or fragment. When views
    provide consistent 3D-tracked or ground-truth ``part_label_map`` IDs,
    callers should pass them directly instead of relying on RGB-only association.
    """
    view_by_id = {v.view_id: v for v in views}
    prototypes: List[np.ndarray] = []
    unified: Dict[str, List[PartMask]] = {}

    for view_id in sorted(per_view_masks.keys()):
        rgb = view_by_id[view_id].image_uint8().astype(np.float64)
        out_list: List[PartMask] = []
        used_pids_in_view: set[int] = set()
        for pm in per_view_masks[view_id]:
            pixels = rgb[pm.mask]
            mean_rgb = pixels.mean(axis=0) if pixels.size > 0 else np.zeros(3)
            best_pid: Optional[int] = None
            best_dist = float("inf")
            for pid, proto in enumerate(prototypes):
                if pid in used_pids_in_view:
                    continue
                dist = float(np.linalg.norm(mean_rgb - proto))
                if dist < best_dist:
                    best_dist = dist
                    best_pid = pid
            if best_pid is not None and best_dist <= color_dist_thresh:
                assigned_pid = best_pid
                # Running deterministic average update
                prototypes[assigned_pid] = 0.5 * (prototypes[assigned_pid] + mean_rgb)
            else:
                assigned_pid = len(prototypes)
                prototypes.append(mean_rgb)
            used_pids_in_view.add(assigned_pid)
            out_list.append(
                PartMask(
                    part_id=assigned_pid,
                    view_id=pm.view_id,
                    mask=pm.mask,
                    bbox_xyxy=pm.bbox_xyxy,
                    area_px=pm.area_px,
                    sam_score=pm.sam_score,
                    label_hint=pm.label_hint,
                )
            )
        unified[view_id] = out_list
    return unified


class OfflineDeterministicMaskExtractor(PartMaskExtractor):
    """Zero-dependency deterministic CPU mask extractor for offline simulation & tests.

    If ``CameraView.part_label_map`` is present (values >= 0 indicate part IDs,
    -1 indicates background), extracts exact masks from it. Otherwise, segments
    foreground pixels (non-background RGB) into deterministic color-quantized parts.
    """

    def __init__(
        self,
        min_mask_area_px: int = 16,
        background_rgb: Tuple[int, int, int] = (255, 255, 255),
        bg_tolerance: float = 12.0,
        sam_score_default: float = 0.94,
    ) -> None:
        self.min_mask_area_px = min_mask_area_px
        self.background_rgb = np.asarray(background_rgb, dtype=np.float64)
        self.bg_tolerance = bg_tolerance
        self.sam_score_default = sam_score_default

    def extract_masks(self, views: Sequence[CameraView]) -> Dict[str, List[PartMask]]:
        if not views:
            raise ValueError("views must be non-empty")

        results: Dict[str, List[PartMask]] = {}
        needs_association = False

        for view in sorted(views, key=lambda v: v.view_id):
            view_masks: List[PartMask] = []
            if view.part_label_map is not None:
                part_ids = sorted(
                    int(pid) for pid in np.unique(view.part_label_map) if int(pid) >= 0
                )
                for pid in part_ids:
                    mask = view.part_label_map == pid
                    area = int(mask.sum())
                    if area < self.min_mask_area_px:
                        continue
                    view_masks.append(
                        PartMask(
                            part_id=pid,
                            view_id=view.view_id,
                            mask=mask,
                            bbox_xyxy=_mask_bbox_xyxy(mask),
                            area_px=area,
                            sam_score=self.sam_score_default,
                        )
                    )
            else:
                needs_association = True
                rgb = view.image_uint8().astype(np.float64)
                fg = np.linalg.norm(rgb - self.background_rgb[None, None, :], axis=-1) > self.bg_tolerance
                if np.any(fg):
                    # Coarse deterministic RGB bin quantization (4 bins per channel)
                    quant = (rgb[fg] // 64).astype(np.int32)
                    codes = quant[:, 0] * 16 + quant[:, 1] * 4 + quant[:, 2]
                    unique_codes, counts = np.unique(codes, return_counts=True)
                    order = np.argsort(-counts)
                    code_map = np.full(fg.shape, -1, dtype=np.int32)
                    code_map[fg] = codes
                    local_pid = 0
                    for idx in order:
                        code = int(unique_codes[idx])
                        mask = code_map == code
                        area = int(mask.sum())
                        if area < self.min_mask_area_px:
                            continue
                        view_masks.append(
                            PartMask(
                                part_id=local_pid,
                                view_id=view.view_id,
                                mask=mask,
                                bbox_xyxy=_mask_bbox_xyxy(mask),
                                area_px=area,
                                sam_score=self.sam_score_default,
                            )
                        )
                        local_pid += 1
            results[view.view_id] = view_masks

        if needs_association:
            return associate_multiview_part_ids(views, results)
        return results


# ---------------------------------------------------------------------------
# 2. Structured VLM Material-Density Query Interface
# ---------------------------------------------------------------------------


def parse_vlm_material_json(
    payload: Mapping[str, Any] | str,
    *,
    part_id: int,
    view_id: str,
    mask_quality: float = 1.0,
    provider: str = "unknown",
    model_name: str = "unknown",
) -> VLMObservation:
    """Validate and parse a structured VLM JSON response into a ``VLMObservation``."""
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2 and lines[-1].strip().startswith("```"):
                text = "\n".join(lines[1:-1]).strip()
        data = json.loads(text)
    else:
        data = dict(payload)

    if not isinstance(data, Mapping):
        raise ValueError(f"VLM response must decode to a JSON object, got {type(data).__name__}")

    raw_class = str(data.get("material_class", "other")).strip().lower()
    if raw_class not in VLM_MATERIAL_CLASSES:
        raw_class = "other"

    if "density_kg_m3" not in data:
        raise ValueError("VLM JSON response missing required key 'density_kg_m3'")
    density = float(data["density_kg_m3"])
    if not math.isfinite(density):
        raise ValueError(f"VLM returned non-finite density_kg_m3: {density}")
    density = float(np.clip(density, DENSITY_MIN_KG_M3, DENSITY_MAX_KG_M3))

    if "confidence" not in data:
        raise ValueError("VLM JSON response missing required key 'confidence'")
    confidence = float(data["confidence"])
    if not math.isfinite(confidence):
        raise ValueError(f"VLM returned non-finite confidence: {confidence}")
    confidence = float(np.clip(confidence, 0.0, 1.0))

    visual_cues = str(data.get("visual_cues", "")).strip()
    is_hollow = bool(data.get("is_hollow_suspected", False))

    return VLMObservation(
        part_id=part_id,
        view_id=view_id,
        material_class=raw_class,
        density_kg_m3=density,
        confidence=confidence,
        visual_cues=visual_cues,
        is_hollow_suspected=is_hollow,
        mask_quality=float(np.clip(mask_quality, 0.0, 1.0)),
        provider=provider,
        model_name=model_name,
        raw_response=dict(data),
    )


class VLMMaterialQueryClient(abc.ABC):
    """Abstract client for structured VLM material-density queries."""

    @abc.abstractmethod
    def query_part(
        self,
        part_crop_uint8: np.ndarray,
        *,
        part_id: int,
        view_id: str,
        mask_quality: float = 1.0,
        object_context: Optional[str] = None,
    ) -> VLMObservation:
        """Query the VLM for material class, density (kg/m^3), and confidence."""


class GeminiFlashVLMClient(VLMMaterialQueryClient):
    """Gemini Flash REST client enforcing structured JSON output schema."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        timeout_sec: float = 30.0,
        max_retries: int = 3,
        endpoint_base: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.endpoint_base = endpoint_base.rstrip("/")

    def _build_request_body(
        self,
        image_b64: str,
        view_id: str,
        object_context: Optional[str],
    ) -> Dict[str, Any]:
        user_prompt = (
            f"Canonical view: {view_id}. Estimate the segmented part's material_class, "
            f"direct bulk density_kg_m3, and confidence in [0, 1]."
        )
        if object_context:
            user_prompt += f" Object context: {object_context}."

        # Gemini responseSchema omits `additionalProperties` for broader API compatibility
        gemini_schema = {
            k: v for k, v in VLM_MATERIAL_RESPONSE_SCHEMA.items() if k != "additionalProperties"
        }
        return {
            "systemInstruction": {"parts": [{"text": VLM_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": user_prompt},
                        {"inlineData": {"mimeType": "image/png", "data": image_b64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json",
                "responseSchema": gemini_schema,
            },
        }

    def query_part(
        self,
        part_crop_uint8: np.ndarray,
        *,
        part_id: int,
        view_id: str,
        mask_quality: float = 1.0,
        object_context: Optional[str] = None,
    ) -> VLMObservation:
        if not self.api_key:
            raise RuntimeError(
                "Gemini API key not configured. Set GEMINI_API_KEY or pass api_key, "
                "or use OfflineDeterministicVLMClient for zero-API CPU testing."
            )

        image_b64 = encode_rgb_to_png_base64(part_crop_uint8)
        body = self._build_request_body(image_b64, view_id, object_context)
        url = f"{self.endpoint_base}/models/{self.model_name}:generateContent?key={self.api_key}"
        payload_bytes = json.dumps(body).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                text = resp_json["candidates"][0]["content"]["parts"][0]["text"]
                return parse_vlm_material_json(
                    text,
                    part_id=part_id,
                    view_id=view_id,
                    mask_quality=mask_quality,
                    provider="gemini",
                    model_name=self.model_name,
                )
            except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (2**attempt))

        raise RuntimeError(
            f"GeminiFlashVLMClient failed after {self.max_retries} attempts: {last_err}"
        ) from last_err


class OpenAICompatibleVLMClient(VLMMaterialQueryClient):
    """OpenAI-compatible Chat Completions VLM client with JSON Schema enforcement."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_sec: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _build_request_body(
        self,
        image_b64: str,
        view_id: str,
        object_context: Optional[str],
    ) -> Dict[str, Any]:
        user_prompt = (
            f"Canonical view: {view_id}. Estimate the segmented part's material_class, "
            f"direct bulk density_kg_m3, and confidence in [0, 1]."
        )
        if object_context:
            user_prompt += f" Object context: {object_context}."

        return {
            "model": self.model_name,
            "temperature": self.temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "physcert3d_mode_b1_material_density",
                    "strict": True,
                    "schema": VLM_MATERIAL_RESPONSE_SCHEMA,
                },
            },
            "messages": [
                {"role": "system", "content": VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_b64}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        }

    def query_part(
        self,
        part_crop_uint8: np.ndarray,
        *,
        part_id: int,
        view_id: str,
        mask_quality: float = 1.0,
        object_context: Optional[str] = None,
    ) -> VLMObservation:
        if not self.api_key:
            raise RuntimeError(
                "OpenAI-compatible API key not configured. Set OPENAI_API_KEY or pass api_key, "
                "or use OfflineDeterministicVLMClient for zero-API CPU testing."
            )

        image_b64 = encode_rgb_to_png_base64(part_crop_uint8)
        body = self._build_request_body(image_b64, view_id, object_context)
        url = f"{self.base_url}/chat/completions"
        payload_bytes = json.dumps(body).encode("utf-8")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
                content = resp_json["choices"][0]["message"]["content"]
                return parse_vlm_material_json(
                    content,
                    part_id=part_id,
                    view_id=view_id,
                    mask_quality=mask_quality,
                    provider="openai_compatible",
                    model_name=self.model_name,
                )
            except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (2**attempt))

        raise RuntimeError(
            f"OpenAICompatibleVLMClient failed after {self.max_retries} attempts: {last_err}"
        ) from last_err


# ---------------------------------------------------------------------------
# 3. Dirichlet-Categorical & Confidence-Weighted Multi-View Fusion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiViewFusionConfig:
    """Hyperparameters for Dirichlet-Categorical + confidence-weighted fusion.

    Attributes
    ----------
    dirichlet_alpha_prior : float, default=0.5
        Symmetric Jeffreys Dirichlet prior per material class.
    min_weight : float, default=1e-3
        Lower clip on per-view confidence * mask_quality weight.
    use_mask_quality_weight : bool, default=True
        Multiply VLM confidence by SAM2 mask quality score.
    epistemic_scale : float, default=0.15
        Calibrated coefficient scaling Dirichlet class-entropy and finite-sample
        concentration uncertainty into density dispersion (kg/m^3).
    min_relative_epistemic_floor : float, default=0.05
        Minimum relative density uncertainty floor (fraction of density_mean)
        guarding against overconfident view-consistent hallucinations where
        cross-view variance collapses to zero.
    hollow_uncertainty_scale : float, default=0.25
        Additional relative epistemic dispersion added in quadrature when a
        part is flagged ``is_hollow_suspected`` across views (accounting for
        unmodeled interior cavity mass uncertainty).
    enable_plausibility_guard : bool, default=True
        When True, checks fused ``density_mean`` against wide coarse physical
        plausibility bounds for ``modal_material_class`` and adds a mismatch
        uncertainty penalty if violated (without replacing the VLM estimate).
    plausibility_penalty_scale : float, default=0.5
        Multiplier on distance outside the physical plausibility interval added
        in quadrature to ``sigma_vlm_kg_m3`` when a plausibility violation occurs.
    """

    dirichlet_alpha_prior: float = 0.5  # Jeffreys prior per material class
    min_weight: float = 1e-3
    use_mask_quality_weight: bool = True
    epistemic_scale: float = 0.15  # Scales Dirichlet entropy + concentration uncertainty
    min_relative_epistemic_floor: float = 0.05
    hollow_uncertainty_scale: float = 0.25
    enable_plausibility_guard: bool = True
    plausibility_penalty_scale: float = 0.5

    def __post_init__(self) -> None:
        if self.dirichlet_alpha_prior <= 0.0:
            raise ValueError("dirichlet_alpha_prior must be > 0")
        if self.min_weight <= 0.0:
            raise ValueError("min_weight must be > 0")
        if self.epistemic_scale < 0.0:
            raise ValueError("epistemic_scale must be >= 0")
        if self.min_relative_epistemic_floor < 0.0:
            raise ValueError("min_relative_epistemic_floor must be >= 0")
        if self.hollow_uncertainty_scale < 0.0:
            raise ValueError("hollow_uncertainty_scale must be >= 0")
        if self.plausibility_penalty_scale < 0.0:
            raise ValueError("plausibility_penalty_scale must be >= 0")


def fuse_part_observations(
    observations: Sequence[VLMObservation],
    config: Optional[MultiViewFusionConfig] = None,
) -> FusedPartDensity:
    """Fuse multi-view VLM observations for a single part.

    Computes:
    - Dirichlet-Categorical posterior over ``VLM_MATERIAL_CLASSES`` using
      confidence-weighted pseudocounts.
    - Confidence-weighted density mean ``density_mean_kg_m3``.
    - Kish reliability-weighted cross-view standard deviation ``cross_view_std_kg_m3``.
    - Combined per-part dispersion ``sigma_vlm_kg_m3`` incorporating both empirical
      cross-view density dispersion and Dirichlet epistemic uncertainty.
    """
    if not observations:
        raise ValueError("observations must be non-empty")

    cfg = config or MultiViewFusionConfig()
    part_ids = {obs.part_id for obs in observations}
    if len(part_ids) != 1:
        raise ValueError(f"Expected observations for a single part_id, got {sorted(part_ids)}")
    part_id = next(iter(part_ids))

    # Deterministic ordering by view_id
    ordered = tuple(sorted(observations, key=lambda o: o.view_id))

    weights = np.array(
        [
            max(
                cfg.min_weight,
                obs.confidence * (obs.mask_quality if cfg.use_mask_quality_weight else 1.0),
            )
            for obs in ordered
        ],
        dtype=np.float64,
    )
    densities = np.array([obs.density_kg_m3 for obs in ordered], dtype=np.float64)
    weight_sum = float(weights.sum())
    norm_weights = weights / weight_sum

    # 1. Confidence-weighted density mean
    density_mean = float(np.sum(norm_weights * densities))

    # 2. Unbiased reliability-weighted cross-view density std (Kish correction)
    sum_w_sq = float(np.sum(norm_weights**2))
    n_eff = float(1.0 / max(sum_w_sq, 1e-12))
    if len(ordered) > 1 and (1.0 - sum_w_sq) > 1e-9:
        weighted_var = float(
            np.sum(norm_weights * (densities - density_mean) ** 2) / (1.0 - sum_w_sq)
        )
        cross_view_std = math.sqrt(max(0.0, weighted_var))
    else:
        cross_view_std = 0.0

    # 3. Dirichlet-Categorical posterior over material classes
    alpha_vec = np.full(len(VLM_MATERIAL_CLASSES), cfg.dirichlet_alpha_prior, dtype=np.float64)
    class_to_idx = {c: i for i, c in enumerate(VLM_MATERIAL_CLASSES)}
    for obs, w in zip(ordered, weights):
        alpha_vec[class_to_idx[obs.material_class]] += float(w)

    total_concentration = float(alpha_vec.sum())
    probs = alpha_vec / total_concentration

    # Deterministic tie-breaking via argmax on fixed VLM_MATERIAL_CLASSES order
    modal_idx = int(np.argmax(probs))
    modal_class = VLM_MATERIAL_CLASSES[modal_idx]
    modal_prob = float(probs[modal_idx])

    # Normalized Shannon entropy in [0, 1]
    k_classes = len(VLM_MATERIAL_CLASSES)
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-15, 1.0))))
    norm_entropy = float(np.clip(entropy / math.log(k_classes), 0.0, 1.0))

    # Epistemic dispersion from class entropy and finite Dirichlet concentration,
    # bounded below by min_relative_epistemic_floor to guard against view-consistent
    # overconfident hallucinations (cross_view_std == 0 with high confidence).
    base_epistemic_std = (
        density_mean
        * cfg.epistemic_scale
        * math.sqrt(norm_entropy + 1.0 / max(total_concentration, 1e-9))
    )
    epistemic_std = max(base_epistemic_std, density_mean * cfg.min_relative_epistemic_floor)

    # Hollow-shell suspicion aggregation (MAJOR-4: surface is_hollow_suspected)
    hollow_flags = np.array([1.0 if obs.is_hollow_suspected else 0.0 for obs in ordered], dtype=np.float64)
    hollow_frac = float(np.sum(norm_weights * hollow_flags))
    is_hollow = bool(hollow_frac >= 0.5)
    hollow_std = (
        density_mean * cfg.hollow_uncertainty_scale * hollow_frac
        if hollow_frac > 0.0
        else 0.0
    )

    # Physical density plausibility sanity check against coarse material-class bounds
    plausibility_violation = False
    plausibility_penalty_std = 0.0
    if cfg.enable_plausibility_guard:
        lo_bound, hi_bound = MATERIAL_DENSITY_PLAUSIBILITY_BOUNDS_KG_M3.get(
            modal_class, (DENSITY_MIN_KG_M3, DENSITY_MAX_KG_M3)
        )
        if density_mean < lo_bound:
            plausibility_violation = True
            plausibility_penalty_std = cfg.plausibility_penalty_scale * (lo_bound - density_mean)
        elif density_mean > hi_bound:
            plausibility_violation = True
            plausibility_penalty_std = cfg.plausibility_penalty_scale * (density_mean - hi_bound)
        if plausibility_violation:
            logger.warning(
                "Mode B1 plausibility guard triggered for part %d: modal_class=%s "
                "with density_mean=%.1f kg/m^3 outside coarse physical bounds [%.1f, %.1f]; "
                "adding %.1f kg/m^3 epistemic penalty.",
                part_id,
                modal_class,
                density_mean,
                lo_bound,
                hi_bound,
                plausibility_penalty_std,
            )

    sigma_vlm = math.sqrt(
        cross_view_std**2
        + epistemic_std**2
        + hollow_std**2
        + plausibility_penalty_std**2
    )

    dirichlet_alpha = {
        cls: float(alpha_vec[i]) for i, cls in enumerate(VLM_MATERIAL_CLASSES)
    }
    posterior_probs = {
        cls: float(probs[i]) for i, cls in enumerate(VLM_MATERIAL_CLASSES)
    }

    return FusedPartDensity(
        part_id=part_id,
        modal_material_class=modal_class,
        modal_class_prob=modal_prob,
        density_mean_kg_m3=density_mean,
        cross_view_std_kg_m3=cross_view_std,
        epistemic_std_kg_m3=epistemic_std,
        sigma_vlm_kg_m3=sigma_vlm,
        dirichlet_alpha=dirichlet_alpha,
        posterior_class_probs=posterior_probs,
        normalized_entropy=norm_entropy,
        mean_confidence=float(np.mean([obs.confidence for obs in ordered])),
        effective_sample_size=n_eff,
        num_views=len(ordered),
        view_ids=tuple(obs.view_id for obs in ordered),
        observations=ordered,
        hollow_suspected_fraction=hollow_frac,
        is_hollow_suspected=is_hollow,
        plausibility_violation=plausibility_violation,
        plausibility_penalty_std_kg_m3=plausibility_penalty_std,
    )


def fuse_multiview_observations(
    observations: Sequence[VLMObservation],
    config: Optional[MultiViewFusionConfig] = None,
) -> Dict[int, FusedPartDensity]:
    """Group multi-view VLM observations by ``part_id`` and fuse each part."""
    grouped: Dict[int, List[VLMObservation]] = {}
    for obs in observations:
        grouped.setdefault(obs.part_id, []).append(obs)
    return {
        pid: fuse_part_observations(grouped[pid], config=config)
        for pid in sorted(grouped.keys())
    }


# ---------------------------------------------------------------------------
# 4. Deterministic 128^3 Voxel Interior Back-Projection & Heterogeneous Inertia
# ---------------------------------------------------------------------------


def compute_voxel_heterogeneous_inertia(
    density_grid: np.ndarray,
    voxel_size: float,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> VoxelInertiaResult:
    """Compute exact rigid-body mass, CoM, and inertia tensor for a 3D voxel density grid.

    Delegates directly to the canonical implementation in
    ``physcert3d.physics.inertia_and_robotics.compute_voxel_heterogeneous_inertia``
    so there is a single source of truth for voxel rigid-body integration and
    ``P_phys`` validation.
    """
    from physcert3d.physics.inertia_and_robotics import (
        compute_voxel_heterogeneous_inertia as _canonical_voxel_inertia,
    )

    grid = np.asarray(density_grid, dtype=np.float64)
    if grid.ndim != 3:
        raise ValueError(f"density_grid must be 3D, got shape {grid.shape}")
    if voxel_size <= 0.0 or not math.isfinite(voxel_size):
        raise ValueError(f"voxel_size must be finite and positive, got {voxel_size}")

    origin_arr = np.asarray(origin, dtype=np.float64)
    if origin_arr.shape != (3,):
        raise ValueError(f"origin must have shape (3,), got {origin_arr.shape}")

    occ_idx = np.argwhere(grid > 0.0)
    if occ_idx.shape[0] == 0:
        raise ValueError("density_grid contains no positive-density occupied voxels")

    densities = grid[occ_idx[:, 0], occ_idx[:, 1], occ_idx[:, 2]]
    centers = origin_arr[None, :] + (occ_idx.astype(np.float64) + 0.5) * float(voxel_size)
    mp = _canonical_voxel_inertia(
        grid_points=centers,
        voxel_size=float(voxel_size),
        densities=densities,
    )

    inertia_tensor = 0.5 * (mp.inertia + mp.inertia.T)
    eigvals, eigvecs = np.linalg.eigh(inertia_tensor)
    order = np.argsort(eigvals)
    return VoxelInertiaResult(
        mass_kg=float(mp.mass),
        com=np.asarray(mp.com, dtype=np.float64),
        inertia_tensor=inertia_tensor,
        principal_moments=eigvals[order],
        principal_axes=eigvecs[:, order],
        volume_m3=float(mp.volume),
        effective_density_kg_m3=float(mp.mass) / max(float(mp.volume), 1e-18),
        occupied_voxel_count=int(occ_idx.shape[0]),
    )


def compute_shrunk_voxel_inertia(
    density_grid_b1: np.ndarray,
    occupancy_grid: np.ndarray,
    voxel_size: float,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    gamma: float = 1.0,
    mode_a_density_kg_m3: float = 1000.0,
) -> VoxelInertiaResult:
    """Compute physically realizable shrunk inertia via convex density-field blending.

    Evaluates ``rho_gamma(x) = (1 - gamma) * mode_a_density_kg_m3 + gamma * rho_b1(x)``
    on occupied voxels for ``gamma in [0, 1]``, guaranteeing ``I_shrunk in P_phys``
    and exact CoM consistency.
    """
    if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be finite and in [0, 1], got {gamma}")
    if not math.isfinite(mode_a_density_kg_m3) or mode_a_density_kg_m3 <= 0.0:
        raise ValueError(
            f"mode_a_density_kg_m3 must be finite and positive, got {mode_a_density_kg_m3}"
        )
    occ = np.asarray(occupancy_grid, dtype=np.bool_)
    rho_b1 = np.asarray(density_grid_b1, dtype=np.float64)
    if occ.shape != rho_b1.shape or occ.ndim != 3:
        raise ValueError(
            f"occupancy_grid {occ.shape} and density_grid_b1 {rho_b1.shape} must be matching 3D grids"
        )
    blended = np.zeros_like(rho_b1, dtype=np.float64)
    blended[occ] = (1.0 - float(gamma)) * float(mode_a_density_kg_m3) + float(gamma) * rho_b1[occ]
    return compute_voxel_heterogeneous_inertia(blended, voxel_size=voxel_size, origin=origin)


def _resolve_external_inertia_fn() -> Callable[..., Any]:
    """Resolve ``physcert3d.physics.inertia_and_robotics.compute_voxel_heterogeneous_inertia``."""
    candidate_modules = (
        "physcert3d.physics.inertia_and_robotics",
        "physcert3d.physics.inertia",
        "physcert3d.physics.voxel_inertia",
        "physcert3d.physics.rigid_body",
    )
    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "compute_voxel_heterogeneous_inertia", None)
            if callable(fn):
                return fn
        except ImportError:
            continue
    return compute_voxel_heterogeneous_inertia


def _coerce_inertia_result(
    raw: Any,
    density_grid: np.ndarray,
    voxel_size: float,
) -> VoxelInertiaResult:
    """Normalize output from an injected or sibling inertia function to ``VoxelInertiaResult``."""
    if isinstance(raw, VoxelInertiaResult):
        return raw

    occ_count = int(np.count_nonzero(density_grid > 0.0))
    vol = occ_count * float(voxel_size**3)

    if isinstance(raw, Mapping):
        mass = float(raw.get("mass_kg", raw.get("mass")))
        com = np.asarray(raw.get("com", raw.get("center_of_mass")), dtype=np.float64)
        inertia = np.asarray(raw.get("inertia_tensor", raw.get("inertia")), dtype=np.float64)
    else:
        mass_val = getattr(raw, "mass_kg", None)
        if mass_val is None:
            mass_val = getattr(raw, "mass")
        com_val = getattr(raw, "com", None)
        if com_val is None:
            com_val = getattr(raw, "center_of_mass")
        inertia_val = getattr(raw, "inertia_tensor", None)
        if inertia_val is None:
            inertia_val = getattr(raw, "inertia")
        mass = float(mass_val)
        com = np.asarray(com_val, dtype=np.float64)
        inertia = np.asarray(inertia_val, dtype=np.float64)

    inertia = 0.5 * (inertia + inertia.T)
    eigvals, eigvecs = np.linalg.eigh(inertia)
    order = np.argsort(eigvals)
    return VoxelInertiaResult(
        mass_kg=mass,
        com=com,
        inertia_tensor=inertia,
        principal_moments=eigvals[order],
        principal_axes=eigvecs[:, order],
        volume_m3=vol,
        effective_density_kg_m3=mass / max(vol, 1e-18),
        occupied_voxel_count=occ_count,
    )


def carve_visual_hull_occupancy(
    views: Sequence[CameraView],
    per_view_masks: Mapping[str, Sequence[PartMask]],
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    resolution: int = 128,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Deterministically carve a ``resolution^3`` visual-hull occupancy grid from 6 views."""
    bmin = np.asarray(bbox_min, dtype=np.float64)
    bmax = np.asarray(bbox_max, dtype=np.float64)
    extents = bmax - bmin
    if np.any(extents <= 0.0):
        raise ValueError(f"Invalid bounding box: min={bmin}, max={bmax}")

    max_extent = float(extents.max())
    voxel_size = max_extent / float(resolution)
    center = 0.5 * (bmin + bmax)
    origin = center - 0.5 * max_extent

    coords_1d = (np.arange(resolution, dtype=np.float64) + 0.5) * voxel_size
    gx, gy, gz = np.meshgrid(
        origin[0] + coords_1d,
        origin[1] + coords_1d,
        origin[2] + coords_1d,
        indexing="ij",
    )
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (R^3, 3)

    occupied = np.ones(pts.shape[0], dtype=np.bool_)
    for view in sorted(views, key=lambda v: v.view_id):
        masks = per_view_masks.get(view.view_id, ())
        if not masks:
            continue
        silhouette = np.zeros((view.height, view.width), dtype=np.bool_)
        for pm in masks:
            silhouette |= pm.mask

        active_idx = np.flatnonzero(occupied)
        if active_idx.size == 0:
            break
        active_pts = pts[active_idx]
        rot = view.extrinsics[:3, :3]
        trans = view.extrinsics[:3, 3]
        cam_pts = active_pts @ rot.T + trans[None, :]
        z = cam_pts[:, 2]
        valid_z = z > 1e-6

        fx, fy = float(view.intrinsics[0, 0]), float(view.intrinsics[1, 1])
        cx, cy = float(view.intrinsics[0, 2]), float(view.intrinsics[1, 2])
        u = np.rint(fx * (cam_pts[:, 0] / np.where(valid_z, z, 1.0)) + cx).astype(np.int32)
        v = np.rint(fy * (cam_pts[:, 1] / np.where(valid_z, z, 1.0)) + cy).astype(np.int32)

        in_bounds = valid_z & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
        keep = np.zeros(active_idx.size, dtype=np.bool_)
        if np.any(in_bounds):
            keep[in_bounds] = silhouette[v[in_bounds], u[in_bounds]]
        occupied[active_idx[~keep]] = False

    return occupied.reshape((resolution, resolution, resolution)), voxel_size, origin


def backproject_part_densities_to_voxels(
    occupancy_grid: np.ndarray,
    voxel_size: float,
    origin: Sequence[float],
    views: Sequence[CameraView],
    per_view_masks: Mapping[str, Sequence[PartMask]],
    part_estimates: Mapping[int, FusedPartDensity],
    depth_tolerance_voxels: float = 1.75,
) -> VoxelBackprojectionResult:
    """Deterministically back-project 2D part masks and fused densities into a 3D voxel grid.

    Algorithm (100% deterministic on CPU):
    1. Identify 6-connected surface voxels of ``occupancy_grid``.
    2. Project surface voxel centers into each canonical view and apply z-buffer
       visibility filtering (using view depth maps if provided, otherwise exact
       per-pixel minimum projected voxel z).
    3. Accumulate confidence-weighted part votes across all views observing each
       surface voxel; assign winning ``part_id`` with deterministic smallest-ID tie-break.
    4. Propagate surface ``part_id`` labels into all occluded interior occupied voxels
       using exact Euclidean Distance Transform (``scipy.ndimage.distance_transform_edt``).
    5. Populate ``density_grid`` with each assigned part's fused mean density.
    """
    occ = np.asarray(occupancy_grid, dtype=np.bool_)
    if occ.ndim != 3:
        raise ValueError(f"occupancy_grid must be 3D, got shape {occ.shape}")
    if not np.any(occ):
        raise ValueError("occupancy_grid contains no occupied voxels")

    origin_arr = np.asarray(origin, dtype=np.float64)
    if origin_arr.shape != (3,):
        raise ValueError(f"origin must have shape (3,), got {origin_arr.shape}")

    part_ids_sorted = sorted(part_estimates.keys())
    if not part_ids_sorted:
        raise ValueError("part_estimates must be non-empty")

    # 1. Surface voxels = occupied voxels with at least one 6-connected empty neighbor
    struct_6 = ndimage.generate_binary_structure(rank=3, connectivity=1)
    eroded = ndimage.binary_erosion(occ, structure=struct_6, border_value=0)
    surface_mask = occ & (~eroded)
    surface_idx = np.argwhere(surface_mask)  # (S, 3)
    surface_pts = origin_arr[None, :] + (surface_idx.astype(np.float64) + 0.5) * float(voxel_size)

    num_surface = surface_idx.shape[0]
    pid_to_col = {pid: col for col, pid in enumerate(part_ids_sorted)}
    vote_scores = np.zeros((num_surface, len(part_ids_sorted)), dtype=np.float64)
    z_tol = float(depth_tolerance_voxels) * float(voxel_size)

    # 2. Project surface voxels into each canonical view with z-buffer occlusion
    for view in sorted(views, key=lambda v: v.view_id):
        masks = per_view_masks.get(view.view_id, ())
        if not masks:
            continue

        # Build deterministic per-pixel part label and score maps for this view
        label_map = np.full((view.height, view.width), -1, dtype=np.int32)
        score_map = np.zeros((view.height, view.width), dtype=np.float64)
        for pm in sorted(masks, key=lambda m: (m.part_id, -m.sam_score)):
            if pm.part_id not in pid_to_col:
                continue
            better = pm.mask & (pm.sam_score >= score_map)
            label_map[better] = pm.part_id
            score_map[better] = pm.sam_score

        rot = view.extrinsics[:3, :3]
        trans = view.extrinsics[:3, 3]
        cam_pts = surface_pts @ rot.T + trans[None, :]
        z = cam_pts[:, 2]
        valid_z = z > 1e-6

        fx, fy = float(view.intrinsics[0, 0]), float(view.intrinsics[1, 1])
        cx, cy = float(view.intrinsics[0, 2]), float(view.intrinsics[1, 2])
        u = np.rint(fx * (cam_pts[:, 0] / np.where(valid_z, z, 1.0)) + cx).astype(np.int32)
        v = np.rint(fy * (cam_pts[:, 1] / np.where(valid_z, z, 1.0)) + cy).astype(np.int32)

        in_bounds = valid_z & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
        if not np.any(in_bounds):
            continue

        ib_indices = np.flatnonzero(in_bounds)
        u_ib = u[ib_indices]
        v_ib = v[ib_indices]
        z_ib = z[ib_indices]

        if view.depth is not None:
            ref_z = view.depth[v_ib, u_ib]
            visible = (ref_z > 0.0) & (z_ib <= ref_z + z_tol)
        else:
            # Compute deterministic per-pixel z-buffer from projected surface voxels
            flat_px = v_ib * view.width + u_ib
            z_buf = np.full(view.height * view.width, np.inf, dtype=np.float64)
            np.minimum.at(z_buf, flat_px, z_ib)
            visible = z_ib <= (z_buf[flat_px] + z_tol)

        vis_indices = ib_indices[visible]
        if vis_indices.size == 0:
            continue

        vis_pids = label_map[v[vis_indices], u[vis_indices]]
        vis_scores = score_map[v[vis_indices], u[vis_indices]]
        has_label = vis_pids >= 0
        if not np.any(has_label):
            continue

        labeled_s_idx = vis_indices[has_label]
        labeled_pids = vis_pids[has_label]
        labeled_scores = vis_scores[has_label]

        for s_i, pid, sc in zip(labeled_s_idx, labeled_pids, labeled_scores):
            col = pid_to_col[int(pid)]
            part_conf = part_estimates[int(pid)].mean_confidence
            vote_scores[int(s_i), col] += float(sc) * max(0.05, float(part_conf))

    # 3. Assign winning part_id on labeled surface voxels
    part_id_grid = np.full(occ.shape, -1, dtype=np.int16)
    max_votes = vote_scores.max(axis=1)
    labeled_surface_mask_1d = max_votes > 0.0
    surface_labeled_count = int(labeled_surface_mask_1d.sum())

    if surface_labeled_count > 0:
        best_cols = np.argmax(vote_scores[labeled_surface_mask_1d], axis=1)
        winning_pids = np.array([part_ids_sorted[int(c)] for c in best_cols], dtype=np.int16)
        ls_idx = surface_idx[labeled_surface_mask_1d]
        part_id_grid[ls_idx[:, 0], ls_idx[:, 1], ls_idx[:, 2]] = winning_pids

    # 4. Propagate labels to interior / occluded occupied voxels via exact Euclidean DT
    labeled_seed_mask = part_id_grid >= 0
    unlabeled_occ_mask = occ & (~labeled_seed_mask)
    interior_propagated_count = 0
    fallback_filled_count = 0

    if np.any(unlabeled_occ_mask):
        if np.any(labeled_seed_mask):
            _, nearest_indices = ndimage.distance_transform_edt(
                ~labeled_seed_mask, return_distances=True, return_indices=True
            )
            ui, uj, uk = np.nonzero(unlabeled_occ_mask)
            ni = nearest_indices[0, ui, uj, uk]
            nj = nearest_indices[1, ui, uj, uk]
            nk = nearest_indices[2, ui, uj, uk]
            part_id_grid[ui, uj, uk] = part_id_grid[ni, nj, nk]
            interior_propagated_count = int(ui.size)
        else:
            # Degenerate fallback: assign first part_id if no surface voxel was visible
            fallback_filled_count = int(unlabeled_occ_mask.sum())
            logger.warning(
                "backproject_part_densities_to_voxels: 0 surface voxels were visible in "
                "any canonical view; falling back to part_id=%d for %d occupied voxels.",
                part_ids_sorted[0],
                fallback_filled_count,
            )
            part_id_grid[unlabeled_occ_mask] = np.int16(part_ids_sorted[0])

    # 5. Populate float32 density_grid from fused part mean densities
    density_grid = np.zeros(occ.shape, dtype=np.float32)
    part_voxel_counts: Dict[int, int] = {}
    for pid in part_ids_sorted:
        pmask = part_id_grid == pid
        cnt = int(pmask.sum())
        part_voxel_counts[pid] = cnt
        if cnt > 0:
            density_grid[pmask] = np.float32(part_estimates[pid].density_mean_kg_m3)

    return VoxelBackprojectionResult(
        density_grid=density_grid,
        part_id_grid=part_id_grid,
        occupancy_grid=occ,
        voxel_size=float(voxel_size),
        origin=origin_arr,
        surface_labeled_count=surface_labeled_count,
        interior_propagated_count=interior_propagated_count,
        fallback_filled_count=fallback_filled_count,
        part_voxel_counts=part_voxel_counts,
    )


# ---------------------------------------------------------------------------
# 5. Offline Deterministic Simulator Mode (Zero API Calls, Pure CPU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimulatedPartMaterial:
    """Synthetic material profile used by ``OfflineDeterministicVLMClient``."""

    material_class: str
    mean_density_kg_m3: float
    base_confidence: float = 0.88
    density_cv: float = 0.06
    is_hollow_suspected: bool = False


class OfflineDeterministicVLMClient(VLMMaterialQueryClient):
    """Zero-API deterministic VLM simulator for reproducible CPU testing.

    Generates view-dependent material and density observations using a seeded
    hash of ``(seed, part_id, view_id)`` so results are invariant to call order.
    Supports either explicit per-part synthetic profiles or automatic deterministic
    appearance-based profiles from crop RGB statistics.
    """

    def __init__(
        self,
        seed: int = 42,
        part_materials: Optional[Mapping[int, SimulatedPartMaterial]] = None,
        misclassification_prob: float = 0.0,
        default_density_cv: float = 0.08,
    ) -> None:
        self.seed = int(seed)
        self.part_materials: Dict[int, SimulatedPartMaterial] = dict(part_materials or {})
        self.misclassification_prob = float(np.clip(misclassification_prob, 0.0, 1.0))
        self.default_density_cv = max(0.0, float(default_density_cv))

    def _rng_for_query(self, part_id: int, view_id: str) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.seed}:{part_id}:{view_id}".encode("utf-8")).digest()
        sub_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
        return np.random.default_rng(sub_seed)

    def _infer_profile_from_crop(self, crop: np.ndarray) -> SimulatedPartMaterial:
        mean_rgb = crop.astype(np.float64).mean(axis=(0, 1))
        r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        saturation = max(r, g, b) - min(r, g, b)

        if saturation < 25.0 and luminance < 140.0:
            return SimulatedPartMaterial("steel", 7800.0, 0.86, self.default_density_cv)
        if saturation < 25.0 and luminance >= 140.0:
            return SimulatedPartMaterial("aluminum", 2700.0, 0.84, self.default_density_cv)
        if r > g > b and (r - b) > 35.0:
            return SimulatedPartMaterial("wood", 680.0, 0.85, self.default_density_cv)
        return SimulatedPartMaterial("plastic", 1150.0, 0.82, self.default_density_cv)

    def query_part(
        self,
        part_crop_uint8: np.ndarray,
        *,
        part_id: int,
        view_id: str,
        mask_quality: float = 1.0,
        object_context: Optional[str] = None,
    ) -> VLMObservation:
        rng = self._rng_for_query(part_id, view_id)
        profile = self.part_materials.get(part_id) or self._infer_profile_from_crop(
            part_crop_uint8
        )

        # Log-normal multiplicative noise ensures strictly positive densities
        cv = profile.density_cv
        if cv > 0.0:
            sigma_ln = math.sqrt(math.log(1.0 + cv**2))
            mu_ln = -0.5 * sigma_ln**2
            density = profile.mean_density_kg_m3 * float(rng.lognormal(mu_ln, sigma_ln))
        else:
            density = profile.mean_density_kg_m3
        density = float(np.clip(density, DENSITY_MIN_KG_M3, DENSITY_MAX_KG_M3))

        mat_class = profile.material_class
        if self.misclassification_prob > 0.0 and float(rng.random()) < self.misclassification_prob:
            alts = [c for c in VLM_MATERIAL_CLASSES if c != mat_class]
            mat_class = alts[int(rng.integers(0, len(alts)))]

        conf_jitter = float(rng.normal(0.0, 0.03))
        confidence = float(np.clip(profile.base_confidence + conf_jitter, 0.05, 0.99))

        payload = {
            "material_class": mat_class,
            "density_kg_m3": round(density, 2),
            "confidence": round(confidence, 4),
            "visual_cues": (
                f"Simulated deterministic cues for part {part_id} on {view_id} view "
                f"(context={object_context or 'generic'})."
            ),
            "is_hollow_suspected": profile.is_hollow_suspected,
        }
        return parse_vlm_material_json(
            payload,
            part_id=part_id,
            view_id=view_id,
            mask_quality=mask_quality,
            provider="offline_simulator",
            model_name=f"deterministic-sim-seed-{self.seed}",
        )


def build_synthetic_multipart_scene(
    resolution: int = 128,
    image_size: Tuple[int, int] = (128, 128),
    voxel_size: float = 0.002,
) -> Dict[str, Any]:
    """Build a deterministic 2-part asymmetric 3D object + 6 canonical rendered views.

    Geometry (in a ``resolution^3`` grid):
    - Part 0 (heavy steel head, dark gray): ``x in [0.55R, 0.85R]``, ``y in [0.25R, 0.75R]``, ``z in [0.30R, 0.70R]``.
    - Part 1 (light wood handle, warm brown): ``x in [0.15R, 0.55R)``, ``y in [0.42R, 0.58R]``, ``z in [0.42R, 0.58R]``.

    Returns a dictionary containing ``views``, ``occupancy_grid``, ``gt_part_grid``,
    ``voxel_size``, ``origin``, and ``part_materials`` ready for CPU testing.
    """
    r = int(resolution)
    gt_part_grid = np.full((r, r, r), -1, dtype=np.int16)

    # Part 0: heavy head on +X side
    x0_a, x0_b = int(0.55 * r), int(0.85 * r)
    y0_a, y0_b = int(0.25 * r), int(0.75 * r)
    z0_a, z0_b = int(0.30 * r), int(0.70 * r)
    gt_part_grid[x0_a:x0_b, y0_a:y0_b, z0_a:z0_b] = 0

    # Part 1: light handle on -X side
    x1_a, x1_b = int(0.15 * r), int(0.55 * r)
    y1_a, y1_b = int(0.42 * r), int(0.58 * r)
    z1_a, z1_b = int(0.42 * r), int(0.58 * r)
    gt_part_grid[x1_a:x1_b, y1_a:y1_b, z1_a:z1_b] = 1

    occ = gt_part_grid >= 0
    extent = r * float(voxel_size)
    origin = np.array([-0.5 * extent, -0.5 * extent, -0.5 * extent], dtype=np.float64)

    # Render surface voxels deterministically into 6 canonical pinhole views
    struct_6 = ndimage.generate_binary_structure(rank=3, connectivity=1)
    surface_mask = occ & (~ndimage.binary_erosion(occ, structure=struct_6, border_value=0))
    surf_idx = np.argwhere(surface_mask)
    surf_pts = origin[None, :] + (surf_idx.astype(np.float64) + 0.5) * float(voxel_size)
    surf_pids = gt_part_grid[surf_idx[:, 0], surf_idx[:, 1], surf_idx[:, 2]]

    part_colors = {
        0: np.array([75, 80, 88], dtype=np.uint8),  # metallic gray
        1: np.array([168, 112, 62], dtype=np.uint8),  # warm wood brown
    }
    cameras = build_canonical_six_view_cameras(
        center=(0.0, 0.0, 0.0),
        distance=extent * 1.8,
        image_size=image_size,
        fov_deg=45.0,
    )

    h, w = image_size
    views: List[CameraView] = []
    for view_id in CANONICAL_VIEW_NAMES:
        intrinsics, extrinsics = cameras[view_id]
        rot = extrinsics[:3, :3]
        trans = extrinsics[:3, 3]
        cam_pts = surf_pts @ rot.T + trans[None, :]
        z = cam_pts[:, 2]
        fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
        cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
        u = np.rint(fx * (cam_pts[:, 0] / z) + cx).astype(np.int32)
        v = np.rint(fy * (cam_pts[:, 1] / z) + cy).astype(np.int32)
        valid = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

        img = np.full((h, w, 3), 255, dtype=np.uint8)
        depth = np.zeros((h, w), dtype=np.float32)
        label_map = np.full((h, w), -1, dtype=np.int32)

        # Deterministic z-sorted splatting (back-to-front so nearest voxel wins)
        v_idx = np.flatnonzero(valid)
        order = v_idx[np.argsort(-z[v_idx])]
        for idx in order:
            ui, vi = int(u[idx]), int(v[idx])
            pid = int(surf_pids[idx])
            img[vi, ui] = part_colors[pid]
            depth[vi, ui] = np.float32(z[idx])
            label_map[vi, ui] = pid

        views.append(
            CameraView(
                view_id=view_id,
                image=img,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                depth=depth,
                part_label_map=label_map,
            )
        )

    part_materials = {
        0: SimulatedPartMaterial("steel", 7850.0, base_confidence=0.91, density_cv=0.05),
        1: SimulatedPartMaterial("wood", 650.0, base_confidence=0.87, density_cv=0.07),
    }

    return {
        "views": views,
        "occupancy_grid": occ,
        "gt_part_grid": gt_part_grid,
        "voxel_size": float(voxel_size),
        "origin": origin,
        "part_materials": part_materials,
    }


# ---------------------------------------------------------------------------
# End-to-End Mode B1 VLM Semantic Density Estimator Orchestrator
# ---------------------------------------------------------------------------


class ModeB1VLMEstimator:
    """End-to-end Mode B1 VLM semantic density and inertial estimator.

    Orchestrates:
    1. Multi-view part segmentation (SAM2 or offline deterministic extractor)
    2. Structured VLM material-density queries (Gemini Flash / OpenAI / offline simulator)
    3. Dirichlet-Categorical & confidence-weighted multi-view fusion
    4. Deterministic 128^3 voxel interior back-projection
    5. Heterogeneous rigid-body inertia via ``compute_voxel_heterogeneous_inertia``
    """

    def __init__(
        self,
        mask_extractor: PartMaskExtractor,
        vlm_client: VLMMaterialQueryClient,
        fusion_config: Optional[MultiViewFusionConfig] = None,
        voxel_resolution: int = 128,
        crop_pad_ratio: float = 0.10,
        inertia_fn: Optional[Callable[..., Any]] = None,
        dry_run: Optional[bool] = None,
    ) -> None:
        if voxel_resolution <= 0:
            raise ValueError(f"voxel_resolution must be positive, got {voxel_resolution}")
        is_offline_client = isinstance(vlm_client, OfflineDeterministicVLMClient)
        is_live_api_client = isinstance(
            vlm_client, (GeminiFlashVLMClient, OpenAICompatibleVLMClient)
        )
        if dry_run is True and is_live_api_client:
            raise ValueError(
                "Cannot use a live API VLM client when dry_run=True; "
                "use OfflineDeterministicVLMClient or create_offline_simulator()."
            )
        if dry_run is False and is_offline_client:
            raise ValueError(
                "Cannot use OfflineDeterministicVLMClient when dry_run=False; "
                "pass dry_run=True or supply a live VLM client."
            )
        self.dry_run: bool = is_offline_client if dry_run is None else bool(dry_run)
        self.mask_extractor = mask_extractor
        self.vlm_client = vlm_client
        self.fusion_config = fusion_config or MultiViewFusionConfig()
        self.voxel_resolution = int(voxel_resolution)
        self.crop_pad_ratio = float(crop_pad_ratio)
        self._inertia_fn = inertia_fn or _resolve_external_inertia_fn()

    @classmethod
    def create_offline_simulator(
        cls,
        seed: int = 42,
        part_materials: Optional[Mapping[int, SimulatedPartMaterial]] = None,
        misclassification_prob: float = 0.0,
        default_density_cv: float = 0.08,
        voxel_resolution: int = 128,
        fusion_config: Optional[MultiViewFusionConfig] = None,
    ) -> "ModeB1VLMEstimator":
        """Factory for zero-API deterministic CPU testing mode (``dry_run=True``)."""
        return cls(
            mask_extractor=OfflineDeterministicMaskExtractor(),
            vlm_client=OfflineDeterministicVLMClient(
                seed=seed,
                part_materials=part_materials,
                misclassification_prob=misclassification_prob,
                default_density_cv=default_density_cv,
            ),
            fusion_config=fusion_config,
            voxel_resolution=voxel_resolution,
            inertia_fn=None,
            dry_run=True,
        )

    def _call_inertia(
        self, density_grid: np.ndarray, voxel_size: float, origin: np.ndarray
    ) -> VoxelInertiaResult:
        """Invoke ``compute_voxel_heterogeneous_inertia`` with signature compatibility."""
        sig = inspect.signature(self._inertia_fn)
        params = sig.parameters
        if "grid_points" in params and "densities" in params:
            occ_idx = np.argwhere(density_grid > 0.0)
            if occ_idx.shape[0] == 0:
                raise ValueError("density_grid contains no positive-density occupied voxels")
            centers = origin[None, :] + (occ_idx.astype(np.float64) + 0.5) * float(voxel_size)
            densities = density_grid[occ_idx[:, 0], occ_idx[:, 1], occ_idx[:, 2]].astype(
                np.float64
            )
            raw = self._inertia_fn(
                grid_points=centers, voxel_size=float(voxel_size), densities=densities
            )
        elif "origin" in params:
            raw = self._inertia_fn(density_grid, voxel_size, origin=origin)
        else:
            raw = self._inertia_fn(density_grid, voxel_size)
        return _coerce_inertia_result(raw, density_grid, voxel_size)

    def estimate(
        self,
        views: Sequence[CameraView],
        *,
        occupancy_grid: Optional[np.ndarray] = None,
        voxel_size: Optional[float] = None,
        origin: Optional[Sequence[float]] = None,
        bbox_min: Optional[Sequence[float]] = None,
        bbox_max: Optional[Sequence[float]] = None,
        object_context: Optional[str] = None,
    ) -> ModeB1EstimationResult:
        """Run the full Mode B1 estimation pipeline on canonical multi-view inputs."""
        if not views:
            raise ValueError("views must be non-empty")

        view_by_id = {v.view_id: v for v in views}
        per_view_masks = self.mask_extractor.extract_masks(views)

        # 2. Query VLM for every segmented (view, part) crop deterministically
        observations: List[VLMObservation] = []
        for view_id in sorted(per_view_masks.keys()):
            view = view_by_id[view_id]
            rgb_u8 = view.image_uint8()
            for pm in sorted(per_view_masks[view_id], key=lambda m: m.part_id):
                crop = extract_part_crop(rgb_u8, pm, pad_ratio=self.crop_pad_ratio)
                obs = self.vlm_client.query_part(
                    crop,
                    part_id=pm.part_id,
                    view_id=view_id,
                    mask_quality=pm.sam_score,
                    object_context=object_context,
                )
                observations.append(obs)

        if not observations:
            raise RuntimeError("No valid part masks were extracted from the provided views")

        # 3. Dirichlet-Categorical + confidence-weighted multi-view fusion
        part_estimates = fuse_multiview_observations(observations, config=self.fusion_config)

        # 4. Prepare 3D occupancy grid (explicit or visual-hull carved at 128^3)
        if occupancy_grid is None:
            if bbox_min is None or bbox_max is None:
                raise ValueError(
                    "Either occupancy_grid (+ voxel_size, origin) or (bbox_min, bbox_max) must be provided"
                )
            occ, resolved_voxel_size, resolved_origin = carve_visual_hull_occupancy(
                views=views,
                per_view_masks=per_view_masks,
                bbox_min=bbox_min,
                bbox_max=bbox_max,
                resolution=self.voxel_resolution,
            )
        else:
            occ = np.asarray(occupancy_grid, dtype=np.bool_)
            if voxel_size is None:
                raise ValueError("voxel_size is required when occupancy_grid is provided")
            resolved_voxel_size = float(voxel_size)
            resolved_origin = (
                np.asarray(origin, dtype=np.float64)
                if origin is not None
                else np.zeros(3, dtype=np.float64)
            )

        backproj = backproject_part_densities_to_voxels(
            occupancy_grid=occ,
            voxel_size=resolved_voxel_size,
            origin=resolved_origin,
            views=views,
            per_view_masks=per_view_masks,
            part_estimates=part_estimates,
        )

        # 5. Compute heterogeneous rigid-body inertia
        inertia = self._call_inertia(
            backproj.density_grid, backproj.voxel_size, backproj.origin
        )

        # 6. Volume-weighted density dispersion + exact first-order Jacobian propagation
        #    to dimensionless CoM dispersion sigma_vlm_com_norm for CRC-PhysRoute (FATAL-1).
        total_voxels = max(1, sum(backproj.part_voxel_counts.values()))
        sigma_vlm_sq = 0.0
        dirichlet_entropy = 0.0
        mean_conf = 0.0
        com_var_trace = 0.0
        hollow_vol_frac = 0.0
        hollow_part_ids: List[int] = []
        plausibility_flagged_ids: List[int] = []
        voxel_vol = float(backproj.voxel_size) ** 3
        total_mass_safe = max(float(inertia.mass_kg), 1e-12)

        for pid, est in part_estimates.items():
            cnt = int(backproj.part_voxel_counts.get(pid, 0))
            vol_frac = float(cnt) / float(total_voxels)
            sigma_vlm_sq += vol_frac * (est.sigma_vlm_kg_m3**2)
            dirichlet_entropy += vol_frac * est.normalized_entropy
            mean_conf += vol_frac * est.mean_confidence
            if est.is_hollow_suspected:
                hollow_part_ids.append(pid)
                hollow_vol_frac += vol_frac
            if est.plausibility_violation:
                plausibility_flagged_ids.append(pid)
            if cnt > 0:
                pmask = backproj.part_id_grid == pid
                p_idx = np.argwhere(pmask)
                p_pts = (
                    backproj.origin[None, :]
                    + (p_idx.astype(np.float64) + 0.5) * float(backproj.voxel_size)
                )
                c_p = p_pts.mean(axis=0)
                vol_p = float(cnt) * voxel_vol
                lever_sq = float(np.sum((c_p - inertia.com) ** 2))
                com_var_trace += (
                    ((vol_p / total_mass_safe) ** 2) * lever_sq * (est.sigma_vlm_kg_m3**2)
                )

        sigma_vlm = math.sqrt(max(0.0, sigma_vlm_sq))
        sigma_vlm_rel = sigma_vlm / max(inertia.effective_density_kg_m3, 1e-9)
        sigma_vlm_com_m = math.sqrt(max(0.0, com_var_trace))

        occ_idx = np.argwhere(backproj.occupancy_grid)
        bbox_diag = float(
            np.linalg.norm(
                (occ_idx.max(axis=0) - occ_idx.min(axis=0) + 1) * float(backproj.voxel_size)
            )
        )
        sigma_vlm_com_norm = sigma_vlm_com_m / max(bbox_diag, 1e-9)

        return ModeB1EstimationResult(
            inertia=inertia,
            backprojection=backproj,
            part_estimates=part_estimates,
            observations=tuple(observations),
            sigma_vlm=sigma_vlm,
            sigma_vlm_relative=sigma_vlm_rel,
            dirichlet_entropy=dirichlet_entropy,
            mean_confidence=mean_conf,
            decoupled_from_track_b=TRACK_B_TABLE_DECOUPLED,
            sigma_vlm_com_m=sigma_vlm_com_m,
            sigma_vlm_com_norm=sigma_vlm_com_norm,
            characteristic_length_m=bbox_diag,
            hollow_suspected_part_ids=tuple(sorted(hollow_part_ids)),
            hollow_volume_fraction=hollow_vol_frac,
            plausibility_flagged_part_ids=tuple(sorted(plausibility_flagged_ids)),
            is_dry_run=self.dry_run,
        )


__all__ = [
    "TRACK_B_TABLE_DECOUPLED",
    "CANONICAL_VIEW_NAMES",
    "VLM_MATERIAL_CLASSES",
    "MATERIAL_DENSITY_PLAUSIBILITY_BOUNDS_KG_M3",
    "VLM_MATERIAL_RESPONSE_SCHEMA",
    "VLM_SYSTEM_PROMPT",
    "CameraView",
    "PartMask",
    "VLMObservation",
    "FusedPartDensity",
    "VoxelInertiaResult",
    "VoxelBackprojectionResult",
    "ModeB1EstimationResult",
    "build_canonical_six_view_cameras",
    "extract_part_crop",
    "encode_rgb_to_png_base64",
    "PartMaskExtractor",
    "SAM2Config",
    "SAM2PartMaskExtractor",
    "associate_multiview_part_ids",
    "OfflineDeterministicMaskExtractor",
    "parse_vlm_material_json",
    "VLMMaterialQueryClient",
    "GeminiFlashVLMClient",
    "OpenAICompatibleVLMClient",
    "MultiViewFusionConfig",
    "fuse_part_observations",
    "fuse_multiview_observations",
    "compute_voxel_heterogeneous_inertia",
    "compute_shrunk_voxel_inertia",
    "carve_visual_hull_occupancy",
    "backproject_part_densities_to_voxels",
    "SimulatedPartMaterial",
    "OfflineDeterministicVLMClient",
    "build_synthetic_multipart_scene",
    "ModeB1VLMEstimator",
]
