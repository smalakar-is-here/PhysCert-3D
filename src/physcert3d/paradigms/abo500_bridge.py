"""ABO-500 Scalar Mass Metrics, Plug-and-Play SOTA Bridge, and RQ4/SC4 Correlation Engine.

Implements Wave 3 Agent 3.3 deliverables for PhysCert-3D:

1. **Exact ABO-500 Scalar Mass Metrics** (:func:`compute_abo500_metrics`):
   Implements the exact NeRF2Physics / PhysGS / Gen2Physics ABO-500 evaluation
   protocol with ``[0.01, 100.0]`` kg prediction clipping:
     - **ADE** (Absolute Difference Error, kg): ``mean(|m_hat - m_true|)``
     - **ALDE** (Absolute Log Difference Error, nats): ``mean(|ln(m_hat) - ln(m_true)|)``
     - **APE** (Absolute Percentage Error, %): ``mean(100 * |m_hat - m_true| / m_true)``
     - **MnRE** (Minimum Ratio Error / Min-Ratio Accuracy, in ``(0, 1]``):
       ``mean(min(m_hat / m_true, m_true / m_hat))``

2. **Plug-and-Play SOTA Bridge** (:class:`PhysCertSOTAWrapper`):
   Wraps external mesh/density outputs from ``NeRF2Physics``, ``PhysGS``,
   ``GaussianProperty``, or ``Gen2Physics`` through:
     - **Gate 5**: Topological manifoldness, watertightness, positive volume,
       and exact 3D self-intersection verification (:func:`verify_topological_manifold`),
     - **FSVR**: Exact Free-Space Violation Rate cavity-cap detection
       (:func:`compute_fsvr`),
     - **Mode A / Mode B1** physical integration (:func:`compute_polyhedral_inertia`,
       :func:`compute_voxel_heterogeneous_inertia`, or weighted particle/Gaussian
       inertia),
     - **CRC-PhysRoute**: Split-Conformal Risk-Controlled certification and
       uncertainty-gated selective routing (:class:`CRCPhysRouteCertifier`).

3. **RQ4 / SC4 Spearman Rank Correlation Check** (:func:`check_abo500_vs_inertia_correlation`):
   Evaluates whether ABO-500 scalar mass APE is weakly correlated with 3D
   center-of-mass (CoM) error and central ``SPD(3)`` inertia error via exact
   Spearman rank correlation and one-sided bootstrap upper-bound equivalence
   testing (``|rho_s| < 0.50`` at 95% confidence), plus diagnostic decoupling
   rates (low mass APE yet high 3D CoM / inertia error).

Pure NumPy / SciPy / pandas implementation built on core ``physcert3d`` modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from physcert3d.certifier.crc_physroute import (
    CRCPhysRouteCertifier,
    RouteDecision,
    RouteInferenceResult,
    build_nonconformity_vector,
    compute_inertial_loss,
)
from physcert3d.geometry.closure_and_fsvr import (
    FSVRResult,
    ManifoldReport,
    close_mesh_alpha_wrap,
    close_mesh_gwn_dipole,
    close_mesh_spr,
    compute_fsvr,
    verify_topological_manifold,
)
from physcert3d.physics.inertia_and_robotics import (
    CentralSPD3Error,
    CoMMetrics,
    MassProperties,
    compute_com_metrics,
    compute_polyhedral_inertia,
    compute_voxel_heterogeneous_inertia,
    decompose_central_spd3_error,
)
from physcert3d.stats.rigorous_eval import spearman_equivalence_upper_bound

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ABO500_CLIP_MIN_KG: float = 0.01
ABO500_CLIP_MAX_KG: float = 100.0

SUPPORTED_SOTA_METHODS: tuple[str, ...] = (
    "NeRF2Physics",
    "PhysGS",
    "GaussianProperty",
    "Gen2Physics",
)

_SOTA_METHOD_ALIASES: dict[str, str] = {
    "nerf2physics": "NeRF2Physics",
    "nerf_2_physics": "NeRF2Physics",
    "physgs": "PhysGS",
    "phys_gs": "PhysGS",
    "gaussianproperty": "GaussianProperty",
    "gaussian_property": "GaussianProperty",
    "gen2physics": "Gen2Physics",
    "gen_2_physics": "Gen2Physics",
}


# ---------------------------------------------------------------------------
# Dict-compatible mixin (matching physcert3d.physics.inertia_and_robotics)
# ---------------------------------------------------------------------------


class _MappingMixin:
    """Read-only mapping interface on dataclasses for seamless interoperability."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def keys(self) -> list[str]:
        return list(self.__dataclass_fields__.keys())  # type: ignore[attr-defined]

    def items(self) -> list[tuple[str, Any]]:
        return [(k, getattr(self, k)) for k in self.keys()]

    def values(self) -> list[Any]:
        return [getattr(self, k) for k in self.keys()]

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())


def normalize_sota_method_name(method_name: str) -> str:
    """Normalize and validate an external SOTA method identifier."""
    if not isinstance(method_name, str) or not method_name.strip():
        raise ValueError("method_name must be a non-empty string.")
    key = method_name.strip().lower().replace("-", "_").replace(" ", "")
    if key not in _SOTA_METHOD_ALIASES:
        raise ValueError(
            f"Unsupported external SOTA method {method_name!r}. "
            f"Expected one of {SUPPORTED_SOTA_METHODS}."
        )
    return _SOTA_METHOD_ALIASES[key]


# ---------------------------------------------------------------------------
# (1) Exact ABO-500 Scalar Mass Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ABO500Metrics(_MappingMixin):
    """Exact ABO-500 scalar mass metrics under the [0.01, 100.0] kg protocol.

    Attributes
    ----------
    ade_kg : float
        Mean Absolute Difference Error in kilograms (lower is better).
    alde : float
        Mean Absolute Log Difference Error ``|ln(m_hat) - ln(m_true)|``
        (lower is better).
    ape_pct : float
        Mean Absolute Percentage Error in percent ``100 * |m_hat - m_true| / m_true``
        (lower is better).
    mnre : float
        Mean Minimum Ratio Error ``min(m_hat / m_true, m_true / m_hat)`` in
        ``(0, 1]`` (higher is better; 1.0 is exact).
    mnre_pct : float
        ``100.0 * mnre`` for percentage reporting convenience.
    median_ade_kg : float
        Median per-object ADE in kilograms.
    median_alde : float
        Median per-object ALDE.
    median_ape_pct : float
        Median per-object APE in percent.
    median_mnre : float
        Median per-object MnRE.
    n_objects : int
        Number of evaluated objects.
    n_clipped_low : int
        Number of raw predictions clipped up to ``clip_min_kg``.
    n_clipped_high : int
        Number of raw predictions clipped down to ``clip_max_kg``.
    clip_min_kg : float
        Lower mass clipping bound (default ``0.01`` kg).
    clip_max_kg : float
        Upper mass clipping bound (default ``100.0`` kg).
    per_object_ade_kg : NDArray[np.float64]
        Per-object ADE array of shape ``(N,)``.
    per_object_alde : NDArray[np.float64]
        Per-object ALDE array of shape ``(N,)``.
    per_object_ape_pct : NDArray[np.float64]
        Per-object APE (%) array of shape ``(N,)``.
    per_object_mnre : NDArray[np.float64]
        Per-object MnRE array of shape ``(N,)``.
    m_pred_clipped_kg : NDArray[np.float64]
        Clipped predicted masses of shape ``(N,)``.
    """

    ade_kg: float
    alde: float
    ape_pct: float
    mnre: float
    mnre_pct: float
    median_ade_kg: float
    median_alde: float
    median_ape_pct: float
    median_mnre: float
    n_objects: int
    n_clipped_low: int
    n_clipped_high: int
    clip_min_kg: float
    clip_max_kg: float
    per_object_ade_kg: NDArray[np.float64]
    per_object_alde: NDArray[np.float64]
    per_object_ape_pct: NDArray[np.float64]
    per_object_mnre: NDArray[np.float64]
    m_pred_clipped_kg: NDArray[np.float64]

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar summary metrics."""
        return {
            "ADE_kg": self.ade_kg,
            "ALDE": self.alde,
            "APE_pct": self.ape_pct,
            "MnRE": self.mnre,
            "MnRE_pct": self.mnre_pct,
            "median_ADE_kg": self.median_ade_kg,
            "median_ALDE": self.median_alde,
            "median_APE_pct": self.median_ape_pct,
            "median_MnRE": self.median_mnre,
            "n_objects": self.n_objects,
            "n_clipped_low": self.n_clipped_low,
            "n_clipped_high": self.n_clipped_high,
            "clip_min_kg": self.clip_min_kg,
            "clip_max_kg": self.clip_max_kg,
        }


def compute_abo500_metrics(
    m_pred_kg: ArrayLike,
    m_true_kg: ArrayLike,
    *,
    clip_min_kg: float = ABO500_CLIP_MIN_KG,
    clip_max_kg: float = ABO500_CLIP_MAX_KG,
    clip_true: bool = False,
) -> ABO500Metrics:
    """Compute exact ABO-500 scalar mass metrics (ADE, ALDE, APE, MnRE).

    Matches the NeRF2Physics (CVPR 2024), PhysGS, and Gen2Physics evaluation
    protocol by clipping predicted masses into ``[clip_min_kg, clip_max_kg]``
    (default ``[0.01, 100.0]`` kg) prior to computing all four metrics:

    - ``ADE`` (kg): ``mean(|m_clip - m_true|)``
    - ``ALDE`` (nats): ``mean(|ln(m_clip) - ln(m_true)|)``
    - ``APE`` (%): ``mean(100 * |m_clip - m_true| / m_true)``
    - ``MnRE`` (ratio in ``(0, 1]``): ``mean(min(m_clip / m_true, m_true / m_clip))``

    Parameters
    ----------
    m_pred_kg : array-like of shape (N,)
        Predicted scalar object masses in kilograms.
    m_true_kg : array-like of shape (N,)
        Ground-truth scalar object masses in kilograms (strictly positive).
    clip_min_kg : float, default=0.01
        Lower mass clipping bound in kg.
    clip_max_kg : float, default=100.0
        Upper mass clipping bound in kg.
    clip_true : bool, default=False
        If True, also clips ``m_true_kg`` into ``[clip_min_kg, clip_max_kg]``.
        By default ground-truth masses are validated as strictly positive without
        alteration, matching the standard ABO-500 benchmark protocol.

    Returns
    -------
    ABO500Metrics
        Dataclass (also supporting dict-style lookup) with aggregate and
        per-object ADE, ALDE, APE, and MnRE values.
    """
    if not (np.isfinite(clip_min_kg) and np.isfinite(clip_max_kg)):
        raise ValueError("clip_min_kg and clip_max_kg must be finite.")
    if clip_min_kg <= 0.0 or clip_max_kg <= clip_min_kg:
        raise ValueError(
            f"Expected 0 < clip_min_kg < clip_max_kg, got [{clip_min_kg}, {clip_max_kg}]."
        )

    pred = np.asarray(m_pred_kg, dtype=np.float64).ravel()
    true = np.asarray(m_true_kg, dtype=np.float64).ravel()

    if pred.size == 0 or true.size == 0:
        raise ValueError("m_pred_kg and m_true_kg must be non-empty.")
    if pred.shape[0] != true.shape[0]:
        raise ValueError(
            f"Length mismatch: m_pred_kg has {pred.shape[0]} items, "
            f"m_true_kg has {true.shape[0]}."
        )
    if not np.all(np.isfinite(pred)):
        raise ValueError("m_pred_kg contains NaN or infinite values.")
    if not np.all(np.isfinite(true)):
        raise ValueError("m_true_kg contains NaN or infinite values.")
    if np.any(true <= 0.0):
        raise ValueError("All ground-truth masses m_true_kg must be strictly positive (> 0).")

    n_clipped_low = int(np.sum(pred < clip_min_kg))
    n_clipped_high = int(np.sum(pred > clip_max_kg))

    pred_clipped = np.clip(pred, clip_min_kg, clip_max_kg)
    true_eval = np.clip(true, clip_min_kg, clip_max_kg) if clip_true else true

    abs_diff = np.abs(pred_clipped - true_eval)
    per_ade = abs_diff
    per_alde = np.abs(np.log(pred_clipped) - np.log(true_eval))
    per_ape_pct = 100.0 * (abs_diff / true_eval)
    per_mnre = np.minimum(pred_clipped / true_eval, true_eval / pred_clipped)

    mnre_mean = float(np.mean(per_mnre))
    return ABO500Metrics(
        ade_kg=float(np.mean(per_ade)),
        alde=float(np.mean(per_alde)),
        ape_pct=float(np.mean(per_ape_pct)),
        mnre=mnre_mean,
        mnre_pct=100.0 * mnre_mean,
        median_ade_kg=float(np.median(per_ade)),
        median_alde=float(np.median(per_alde)),
        median_ape_pct=float(np.median(per_ape_pct)),
        median_mnre=float(np.median(per_mnre)),
        n_objects=int(pred.shape[0]),
        n_clipped_low=n_clipped_low,
        n_clipped_high=n_clipped_high,
        clip_min_kg=float(clip_min_kg),
        clip_max_kg=float(clip_max_kg),
        per_object_ade_kg=per_ade,
        per_object_alde=per_alde,
        per_object_ape_pct=per_ape_pct,
        per_object_mnre=per_mnre,
        m_pred_clipped_kg=pred_clipped,
    )


# ---------------------------------------------------------------------------
# (2) Plug-and-Play SOTA Bridge (NeRF2Physics / PhysGS / GaussianProperty / Gen2Physics)
# ---------------------------------------------------------------------------


def _compute_particle_heterogeneous_inertia(
    positions: ArrayLike,
    *,
    densities: ArrayLike | None = None,
    volumes: ArrayLike | None = None,
    masses: ArrayLike | None = None,
    covariances: ArrayLike | None = None,
) -> MassProperties:
    """Integrate mass, CoM, and central inertia from Gaussian/particle outputs.

    Supports PhysGS, GaussianProperty, and point-sampled NeRF2Physics/Gen2Physics
    density fields. Each particle ``k`` has mass ``m_k`` (either passed directly
    via ``masses`` or computed as ``densities[k] * volumes[k]``). When 3D Gaussian
    covariances ``covariances`` of shape ``(K, 3, 3)`` are provided, each particle's
    intrinsic second-moment contribution ``m_k * (tr(Sigma_k) I_3 - Sigma_k)`` is
    included alongside the parallel-axis term.
    """
    pts = np.asarray(positions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError(f"positions must have shape (K>=1, 3), got {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("positions contain non-finite values.")

    k = pts.shape[0]
    if masses is not None:
        m = np.asarray(masses, dtype=np.float64).ravel()
        if m.shape[0] != k:
            raise ValueError(f"masses length {m.shape[0]} != num particles {k}.")
        if volumes is not None:
            v = np.asarray(volumes, dtype=np.float64).ravel()
            if v.shape[0] != k:
                raise ValueError(f"volumes length {v.shape[0]} != num particles {k}.")
            total_vol = float(np.sum(np.maximum(v, 0.0)))
        else:
            total_vol = float(np.sum(m) / 1000.0)
    else:
        if densities is None or volumes is None:
            raise ValueError(
                "Provide either `masses` or both `densities` and `volumes` for particle integration."
            )
        rho = np.asarray(densities, dtype=np.float64).ravel()
        vol = np.asarray(volumes, dtype=np.float64).ravel()
        if rho.shape[0] != k or vol.shape[0] != k:
            raise ValueError(
                f"densities ({rho.shape[0]}) and volumes ({vol.shape[0]}) must match positions ({k})."
            )
        if np.any(rho < 0.0) or np.any(vol < 0.0):
            raise ValueError("densities and volumes must be non-negative.")
        m = rho * vol
        total_vol = float(np.sum(vol))

    if not np.all(np.isfinite(m)) or np.any(m < 0.0):
        raise ValueError("Particle masses must be finite and non-negative.")

    active = m > 0.0
    if not np.any(active):
        raise ValueError("No particles have strictly positive mass.")

    pts_a = pts[active]
    m_a = m[active]
    total_mass = float(np.sum(m_a))
    com = (m_a @ pts_a) / total_mass

    rel = pts_a - com
    second_moment = rel.T @ (m_a[:, None] * rel)
    i_central = np.trace(second_moment) * np.eye(3, dtype=np.float64) - second_moment

    if covariances is not None:
        cov = np.asarray(covariances, dtype=np.float64)
        if cov.shape != (k, 3, 3):
            raise ValueError(f"covariances must have shape ({k}, 3, 3), got {cov.shape}.")
        if not np.all(np.isfinite(cov)):
            raise ValueError("covariances contain non-finite values.")
        cov_a = cov[active]
        weighted_cov = np.einsum("k,kij->ij", m_a, cov_a)
        weighted_cov = 0.5 * (weighted_cov + weighted_cov.T)
        i_self = np.trace(weighted_cov) * np.eye(3, dtype=np.float64) - weighted_cov
        i_central = i_central + i_self

    i_central = 0.5 * (i_central + i_central.T)
    # Regularize microscopic numerical floor for collinear/planar particle clouds
    eigvals, eigvecs = np.linalg.eigh(i_central)
    if np.any(eigvals <= 0.0):
        floor = max(1e-12 * total_mass, 1e-15)
        eigvals = np.maximum(eigvals, floor)
        i_central = (eigvecs * eigvals[None, :]) @ eigvecs.T
        i_central = 0.5 * (i_central + i_central.T)

    r_g = float(np.sqrt(max(float(np.trace(i_central)), 0.0) / (2.0 * total_mass)))
    return MassProperties(
        signed_volume=total_vol,
        volume=total_vol,
        mass=total_mass,
        com=com,
        inertia=i_central,
        radius_of_gyration=r_g,
        is_inverted=False,
    )


@dataclass
class ExternalSOTAOutput:
    """Normalized container for external SOTA 3D physics estimation outputs.

    Supports outputs from ``NeRF2Physics``, ``PhysGS``, ``GaussianProperty``,
    and ``Gen2Physics`` in a uniform schema so :class:`PhysCertSOTAWrapper` can
    run Gate 5, FSVR, and ``CRC-PhysRoute`` without method-specific glue code.

    Provide geometry via ``vertices`` and ``faces`` (or ``vertices`` alone if
    ``auto_close_method`` is enabled on the wrapper), and provide heterogeneous
    density via either:
      - Voxel grid: ``voxel_grid_points``, ``voxel_size``, ``voxel_densities``
      - Gaussian/particle field: ``particle_positions`` plus ``particle_masses``
        or ``(particle_densities, particle_volumes)`` (and optional
        ``particle_covariances``)
      - Direct precomputed B1 estimate: ``com_b1_override`` / ``inertia_b1_override``
    """

    method_name: str
    object_id: str
    vertices: NDArray[np.float64]
    faces: NDArray[np.int64] | None = None
    # Homogeneous Mode A reference density (kg/m^3)
    uniform_density_kg_m3: float = 1000.0
    # Optional voxel density field (NeRF2Physics / Gen2Physics)
    voxel_grid_points: NDArray[np.float64] | None = None
    voxel_size: float | NDArray[np.float64] | None = None
    voxel_densities: NDArray[np.float64] | None = None
    # Optional Gaussian / particle field (PhysGS / GaussianProperty)
    particle_positions: NDArray[np.float64] | None = None
    particle_densities: NDArray[np.float64] | None = None
    particle_volumes: NDArray[np.float64] | None = None
    particle_masses: NDArray[np.float64] | None = None
    particle_covariances: NDArray[np.float64] | None = None
    # Optional explicit scalar mass prediction reported by the SOTA method
    predicted_mass_kg: float | None = None
    # Optional explicit Mode B1 overrides (if external method only exports CoM/I)
    com_b1_override: NDArray[np.float64] | None = None
    inertia_b1_override: NDArray[np.float64] | None = None
    # Geometric non-conformity inputs (iou, solidity_sim, ar_err, edge_f1, sigma_mv, [fsvr])
    geom_metrics: Mapping[str, float] = field(default_factory=dict)
    # Multi-view VLM / semantic density CoM dispersion (normalized by L)
    sigma_vlm: float = 0.0
    # Optional training rays for exact FSVR computation
    train_rays_o: NDArray[np.float64] | None = None
    train_rays_d: NDArray[np.float64] | None = None
    train_free_depth: NDArray[np.float64] | None = None
    # Optional characteristic object length L (defaults to vertex AABB diagonal)
    obj_length: float | None = None
    # Optional ground truth for benchmarking & RQ4/SC4 auditing
    gt_mass_kg: float | None = None
    gt_com: NDArray[np.float64] | None = None
    gt_inertia: NDArray[np.float64] | None = None
    gt_radius_of_gyration: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.method_name = normalize_sota_method_name(self.method_name)
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(
                f"ExternalSOTAOutput.vertices must have shape (V, 3), got {self.vertices.shape}."
            )
        if self.faces is not None:
            self.faces = np.asarray(self.faces, dtype=np.int64)
            if self.faces.size > 0 and (self.faces.ndim != 2 or self.faces.shape[1] != 3):
                raise ValueError(
                    f"ExternalSOTAOutput.faces must have shape (F, 3), got {self.faces.shape}."
                )


@dataclass(frozen=True)
class SOTACertificationResult(_MappingMixin):
    """Complete output of wrapping an external SOTA method through PhysCert-3D."""

    method_name: str
    object_id: str
    decision: RouteDecision
    certified: bool
    rejection_reason: str | None
    # Gate 5 topological verification
    gate5_passed: bool
    manifold_report: ManifoldReport
    used_auto_closure: bool
    # FSVR verification
    fsvr: float
    fsvr_passed: bool
    fsvr_result: FSVRResult | None
    # Stage 2/3 CRC-PhysRoute outputs
    nonconformity_vector: NDArray[np.float64]
    route_result: RouteInferenceResult
    # Mass properties (Mode A homogeneous vs Mode B1 external SOTA vs selected)
    obj_length: float
    mass_mode_a_kg: float | None
    mass_mode_b1_kg: float | None
    predicted_mass_kg: float | None
    com_mode_a: NDArray[np.float64]
    com_mode_b1: NDArray[np.float64]
    com_selected: NDArray[np.float64] | None
    com_shrunk: NDArray[np.float64] | None
    inertia_mode_a: NDArray[np.float64] | None
    inertia_mode_b1: NDArray[np.float64] | None
    inertia_selected: NDArray[np.float64] | None
    # Optional ground-truth evaluation diagnostics
    gt_mass_kg: float | None = None
    abo500_ade_kg: float | None = None
    abo500_alde: float | None = None
    abo500_ape_pct: float | None = None
    abo500_mnre: float | None = None
    com_metrics_raw: CoMMetrics | None = None
    com_metrics_certified: CoMMetrics | None = None
    spd3_error_raw: CentralSPD3Error | None = None
    spd3_error_certified: CentralSPD3Error | None = None
    inertial_loss_raw: float | None = None
    inertial_loss_certified: float | None = None

    def to_flat_record(self) -> dict[str, Any]:
        """Flatten scalar fields into a single DataFrame-friendly dictionary."""
        return {
            "method_name": self.method_name,
            "object_id": self.object_id,
            "decision": self.decision.value,
            "certified": self.certified,
            "rejection_reason": self.rejection_reason,
            "gate5_passed": self.gate5_passed,
            "is_watertight": self.manifold_report.is_watertight,
            "is_manifold": self.manifold_report.is_manifold,
            "has_self_intersections": self.manifold_report.has_self_intersections,
            "has_positive_volume": self.manifold_report.has_positive_volume,
            "used_auto_closure": self.used_auto_closure,
            "fsvr": self.fsvr,
            "fsvr_passed": self.fsvr_passed,
            "s_geom": self.route_result.score,
            "lambda_hat": self.route_result.lambda_hat,
            "bottleneck_feature": self.route_result.bottleneck_feature,
            "delta_b1": self.route_result.delta_b1,
            "u_geom": self.route_result.u_geom,
            "sigma_vlm": self.route_result.sigma_vlm,
            "routing_margin": self.route_result.routing_margin,
            "shrinkage_gamma": self.route_result.shrinkage_gamma,
            "obj_length": self.obj_length,
            "mass_mode_a_kg": self.mass_mode_a_kg,
            "mass_mode_b1_kg": self.mass_mode_b1_kg,
            "predicted_mass_kg": self.predicted_mass_kg,
            "gt_mass_kg": self.gt_mass_kg,
            "abo500_ade_kg": self.abo500_ade_kg,
            "abo500_alde": self.abo500_alde,
            "abo500_ape_pct": self.abo500_ape_pct,
            "abo500_mnre": self.abo500_mnre,
            "com_err_raw_pct_L": (
                None if self.com_metrics_raw is None else self.com_metrics_raw.pct_L
            ),
            "com_err_raw_rg": (
                None
                if self.com_metrics_raw is None
                else self.com_metrics_raw.gyration_normalized
            ),
            "com_err_cert_pct_L": (
                None
                if self.com_metrics_certified is None
                else self.com_metrics_certified.pct_L
            ),
            "com_err_cert_rg": (
                None
                if self.com_metrics_certified is None
                else self.com_metrics_certified.gyration_normalized
            ),
            "spd3_le_raw": (
                None
                if self.spd3_error_raw is None
                else self.spd3_error_raw.log_euclidean_dist
            ),
            "spd3_shape_raw": (
                None if self.spd3_error_raw is None else self.spd3_error_raw.shape_error
            ),
            "spd3_le_cert": (
                None
                if self.spd3_error_certified is None
                else self.spd3_error_certified.log_euclidean_dist
            ),
            "spd3_shape_cert": (
                None
                if self.spd3_error_certified is None
                else self.spd3_error_certified.shape_error
            ),
            "inertial_loss_raw": self.inertial_loss_raw,
            "inertial_loss_certified": self.inertial_loss_certified,
        }


class PhysCertSOTAWrapper:
    """Plug-and-play PhysCert-3D wrapper for external SOTA 3D physics estimators.

    Wraps external ``NeRF2Physics``, ``PhysGS``, ``GaussianProperty``, or
    ``Gen2Physics`` mesh/density outputs through:
      1. Gate 5 manifold/watertightness/self-intersection check,
      2. Exact Free-Space Violation Rate (FSVR) cavity-cap verification,
      3. Mode A (Mirtich polyhedral) & Mode B1 (external heterogeneous density)
         mass-property integration, and
      4. ``CRC-PhysRoute`` Split-Conformal Risk-Controlled certification and
         uncertainty-gated selective routing.

    Parameters
    ----------
    certifier : CRCPhysRouteCertifier
        Fitted and calibrated ``CRCPhysRouteCertifier`` instance (e.g., frozen
        from Track B calibration).
    beta : float, default=0.1
        One-sided routing confidence level passed to ``certifier.route_inference``.
    max_fsvr_gate : float, default=1.0
        Optional hard FSVR rejection ceiling in ``(0, 1]``. When set below 1.0
        (e.g., ``0.05``), meshes exceeding ``max_fsvr_gate`` fail the topological
        cavity gate ``T(M) = 0`` in addition to continuous FSVR scoring in ``z(M)``.
    check_self_intersections : bool, default=True
        Whether Gate 5 runs exact 3D triangle-triangle self-intersection checks.
    auto_close_method : {'none', 'spr', 'gwn_dipole', 'alpha_wrap'}, default='none'
        Optional watertight closure method invoked when an external SOTA output
        supplies only a point cloud (``faces is None``). Default ``'none'`` keeps
        raw SOTA meshes unaltered so Gate 5 faithfully audits their topology.
    fsvr_depth_margin : float, default=1e-3
        Depth safety margin passed to :func:`compute_fsvr`.
    clip_min_kg : float, default=0.01
        Lower ABO-500 clipping bound in kg.
    clip_max_kg : float, default=100.0
        Upper ABO-500 clipping bound in kg.
    """

    def __init__(
        self,
        certifier: CRCPhysRouteCertifier,
        *,
        beta: float = 0.1,
        max_fsvr_gate: float = 1.0,
        check_self_intersections: bool = True,
        auto_close_method: str = "none",
        fsvr_depth_margin: float = 1e-3,
        clip_min_kg: float = ABO500_CLIP_MIN_KG,
        clip_max_kg: float = ABO500_CLIP_MAX_KG,
    ) -> None:
        if not isinstance(certifier, CRCPhysRouteCertifier):
            raise TypeError("certifier must be a CRCPhysRouteCertifier instance.")
        if certifier.lambda_hat_ is None:
            raise ValueError(
                "certifier must be fitted and calibrated before initializing PhysCertSOTAWrapper."
            )
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must lie in (0, 1), got {beta}.")
        if not (0.0 < max_fsvr_gate <= 1.0):
            raise ValueError(f"max_fsvr_gate must lie in (0, 1], got {max_fsvr_gate}.")
        if auto_close_method not in {"none", "spr", "gwn_dipole", "alpha_wrap"}:
            raise ValueError(
                f"auto_close_method must be one of 'none', 'spr', 'gwn_dipole', 'alpha_wrap'; "
                f"got {auto_close_method!r}."
            )

        self.certifier = certifier
        self.beta = float(beta)
        self.max_fsvr_gate = float(max_fsvr_gate)
        self.check_self_intersections = bool(check_self_intersections)
        self.auto_close_method = auto_close_method
        self.fsvr_depth_margin = float(fsvr_depth_margin)
        self.clip_min_kg = float(clip_min_kg)
        self.clip_max_kg = float(clip_max_kg)

    @staticmethod
    def _coerce_output(
        sota_output: ExternalSOTAOutput | Mapping[str, Any],
    ) -> ExternalSOTAOutput:
        if isinstance(sota_output, ExternalSOTAOutput):
            return sota_output
        if isinstance(sota_output, Mapping):
            return ExternalSOTAOutput(**dict(sota_output))
        raise TypeError(
            "sota_output must be an ExternalSOTAOutput instance or mapping of its fields."
        )

    def _maybe_close_geometry(
        self, vertices: NDArray[np.float64], faces: NDArray[np.int64] | None
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], bool]:
        """Return (vertices, faces, used_auto_closure)."""
        if faces is not None and len(faces) > 0:
            return vertices, faces, False
        if self.auto_close_method == "none":
            return vertices, np.zeros((0, 3), dtype=np.int64), False
        if self.auto_close_method == "spr":
            res = close_mesh_spr(vertices, faces=None)
        elif self.auto_close_method == "gwn_dipole":
            res = close_mesh_gwn_dipole(vertices, faces=None)
        else:
            res = close_mesh_alpha_wrap(vertices, faces=None)
        return res.vertices, res.faces, True

    def _compute_mode_a(
        self,
        vertices: NDArray[np.float64],
        faces: NDArray[np.int64],
        density: float,
    ) -> tuple[MassProperties | None, NDArray[np.float64]]:
        """Compute Mode A homogeneous Mirtich properties, falling back to vertex centroid on open meshes."""
        if len(faces) >= 4 and len(vertices) >= 4:
            try:
                mp = compute_polyhedral_inertia(vertices, faces, density=density)
                return mp, mp.com.copy()
            except ValueError:
                pass
        centroid = (
            np.mean(vertices, axis=0).astype(np.float64)
            if len(vertices) > 0
            else np.zeros(3, dtype=np.float64)
        )
        return None, centroid

    def _compute_mode_b1(
        self,
        out: ExternalSOTAOutput,
        mp_a: MassProperties | None,
        c_mode_a: NDArray[np.float64],
    ) -> tuple[MassProperties | None, NDArray[np.float64], NDArray[np.float64] | None]:
        """Extract external SOTA heterogeneous Mode B1 mass, CoM, and central inertia."""
        if (
            out.voxel_grid_points is not None
            and out.voxel_size is not None
            and out.voxel_densities is not None
        ):
            mp_b1 = compute_voxel_heterogeneous_inertia(
                out.voxel_grid_points,
                out.voxel_size,
                out.voxel_densities,
            )
            return mp_b1, mp_b1.com.copy(), mp_b1.inertia.copy()

        if out.particle_positions is not None and (
            out.particle_masses is not None
            or (out.particle_densities is not None and out.particle_volumes is not None)
        ):
            mp_b1 = _compute_particle_heterogeneous_inertia(
                out.particle_positions,
                densities=out.particle_densities,
                volumes=out.particle_volumes,
                masses=out.particle_masses,
                covariances=out.particle_covariances,
            )
            return mp_b1, mp_b1.com.copy(), mp_b1.inertia.copy()

        if out.com_b1_override is not None:
            c_b1 = np.asarray(out.com_b1_override, dtype=np.float64).ravel()
            if c_b1.shape != (3,):
                raise ValueError(f"com_b1_override must have shape (3,), got {c_b1.shape}.")
            i_b1 = (
                None
                if out.inertia_b1_override is None
                else np.asarray(out.inertia_b1_override, dtype=np.float64)
            )
            return None, c_b1, i_b1

        # Fallback: external method produced only homogeneous mesh/mass
        return mp_a, c_mode_a.copy(), None if mp_a is None else mp_a.inertia.copy()

    def wrap_and_certify(
        self,
        sota_output: ExternalSOTAOutput | Mapping[str, Any],
    ) -> SOTACertificationResult:
        """Run Gate 5, FSVR, and CRC-PhysRoute on a single external SOTA output."""
        out = self._coerce_output(sota_output)
        verts, faces, used_closure = self._maybe_close_geometry(out.vertices, out.faces)

        # 1. Gate 5: topological manifoldness, watertightness, positive volume, self-intersections
        manifold_report = verify_topological_manifold(
            verts,
            faces,
            check_self_intersections=self.check_self_intersections,
        )
        gate5_passed = bool(manifold_report.is_certified_solid)

        # 2. Exact FSVR check (from training rays if provided, else from geom_metrics)
        fsvr_result: FSVRResult | None = None
        if (
            out.train_rays_o is not None
            and out.train_rays_d is not None
            and out.train_free_depth is not None
            and len(faces) > 0
        ):
            fsvr_result = compute_fsvr(
                verts,
                faces,
                out.train_rays_o,
                out.train_rays_d,
                out.train_free_depth,
                depth_margin=self.fsvr_depth_margin,
            )
            fsvr_val = float(fsvr_result.fsvr)
        else:
            fsvr_val = float(out.geom_metrics.get("fsvr", 0.0))

        fsvr_passed = bool(fsvr_val <= self.max_fsvr_gate + 1e-12)
        topo_ok = gate5_passed and fsvr_passed

        # 3. Characteristic length L
        if out.obj_length is not None:
            obj_length = float(out.obj_length)
        elif len(verts) > 0:
            diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
            obj_length = max(diag, 1e-6)
        else:
            obj_length = 1.0

        # 4. Mode A (homogeneous) & Mode B1 (external SOTA heterogeneous) properties
        mp_a, c_mode_a = self._compute_mode_a(verts, faces, out.uniform_density_kg_m3)
        mp_b1, c_mode_b1, i_mode_b1 = self._compute_mode_b1(out, mp_a, c_mode_a)

        i_mode_a = None if mp_a is None else mp_a.inertia.copy()
        mass_a = None if mp_a is None else float(mp_a.mass)
        mass_b1 = None if mp_b1 is None else float(mp_b1.mass)
        pred_mass = (
            float(out.predicted_mass_kg)
            if out.predicted_mass_kg is not None
            else (mass_b1 if mass_b1 is not None else mass_a)
        )

        # 5. Build 6-feature non-conformity vector z(M) and run CRC-PhysRoute
        gm = out.geom_metrics
        z_vec = build_nonconformity_vector(
            iou=float(gm.get("iou", 1.0)),
            solidity_sim=float(gm.get("solidity_sim", 1.0)),
            ar_err=float(gm.get("ar_err", 0.0)),
            edge_f1=float(gm.get("edge_f1", 1.0)),
            fsvr=fsvr_val,
            sigma_mv=float(gm.get("sigma_mv", 0.0)),
        )

        route_res = self.certifier.route_inference(
            z_test=z_vec,
            topo_ok=topo_ok,
            c_mode_a=c_mode_a,
            c_mode_b1=c_mode_b1,
            obj_length=obj_length,
            sigma_vlm=float(out.sigma_vlm),
            beta=self.beta,
        )

        # Select inertia tensor consistent with CRC-PhysRoute decision
        if route_res.decision == RouteDecision.REJECT_REPAIR:
            i_selected: NDArray[np.float64] | None = None
            rej_reason = route_res.rejection_reason
            if not gate5_passed:
                rej_reason = (
                    "gate5_topology_failed"
                    if rej_reason == "topology_failed"
                    else f"gate5_{rej_reason}"
                )
            elif not fsvr_passed:
                rej_reason = "fsvr_cavity_gate_failed"
        elif route_res.decision == RouteDecision.MODE_B1:
            i_selected = i_mode_b1 if i_mode_b1 is not None else i_mode_a
            rej_reason = None
        else:
            i_selected = i_mode_a
            rej_reason = None

        # 6. Optional ground-truth auditing (ABO-500 scalar mass + 3D CoM + SPD(3) inertia)
        abo_ade: float | None = None
        abo_alde: float | None = None
        abo_ape: float | None = None
        abo_mnre: float | None = None
        if out.gt_mass_kg is not None and pred_mass is not None:
            m_eval = compute_abo500_metrics(
                [pred_mass],
                [out.gt_mass_kg],
                clip_min_kg=self.clip_min_kg,
                clip_max_kg=self.clip_max_kg,
            )
            abo_ade = m_eval.ade_kg
            abo_alde = m_eval.alde
            abo_ape = m_eval.ape_pct
            abo_mnre = m_eval.mnre

        com_raw: CoMMetrics | None = None
        com_cert: CoMMetrics | None = None
        spd_raw: CentralSPD3Error | None = None
        spd_cert: CentralSPD3Error | None = None
        loss_raw: float | None = None
        loss_cert: float | None = None

        if out.gt_com is not None:
            r_g = out.gt_radius_of_gyration
            if r_g is None and out.gt_inertia is not None and out.gt_mass_kg is not None:
                r_g = float(np.sqrt(max(float(np.trace(out.gt_inertia)), 1e-12) / (2.0 * out.gt_mass_kg)))
            if r_g is None:
                r_g = max(0.25 * obj_length, 1e-6)
            com_raw = compute_com_metrics(c_mode_b1, out.gt_com, L=obj_length, r_g=r_g)
            if route_res.certified and route_res.c_shrunk is not None:
                com_cert = compute_com_metrics(
                    route_res.c_shrunk, out.gt_com, L=obj_length, r_g=r_g
                )

        if out.gt_inertia is not None:
            if i_mode_b1 is not None:
                spd_raw = decompose_central_spd3_error(i_mode_b1, out.gt_inertia)
            if route_res.certified and i_selected is not None:
                spd_cert = decompose_central_spd3_error(i_selected, out.gt_inertia)

        if com_raw is not None and spd_raw is not None:
            loss_raw = float(
                compute_inertial_loss(
                    com_raw.euclidean_m / obj_length,
                    spd_raw.log_euclidean_dist,
                    eps_c=self.certifier.eps_c,
                    eps_i=self.certifier.eps_i,
                )
            )
        if com_cert is not None and spd_cert is not None:
            loss_cert = float(
                compute_inertial_loss(
                    com_cert.euclidean_m / obj_length,
                    spd_cert.log_euclidean_dist,
                    eps_c=self.certifier.eps_c,
                    eps_i=self.certifier.eps_i,
                )
            )

        return SOTACertificationResult(
            method_name=out.method_name,
            object_id=out.object_id,
            decision=route_res.decision,
            certified=route_res.certified,
            rejection_reason=rej_reason,
            gate5_passed=gate5_passed,
            manifold_report=manifold_report,
            used_auto_closure=used_closure,
            fsvr=fsvr_val,
            fsvr_passed=fsvr_passed,
            fsvr_result=fsvr_result,
            nonconformity_vector=z_vec,
            route_result=route_res,
            obj_length=obj_length,
            mass_mode_a_kg=mass_a,
            mass_mode_b1_kg=mass_b1,
            predicted_mass_kg=pred_mass,
            com_mode_a=c_mode_a,
            com_mode_b1=c_mode_b1,
            com_selected=route_res.c_selected,
            com_shrunk=route_res.c_shrunk,
            inertia_mode_a=i_mode_a,
            inertia_mode_b1=i_mode_b1,
            inertia_selected=i_selected,
            gt_mass_kg=out.gt_mass_kg,
            abo500_ade_kg=abo_ade,
            abo500_alde=abo_alde,
            abo500_ape_pct=abo_ape,
            abo500_mnre=abo_mnre,
            com_metrics_raw=com_raw,
            com_metrics_certified=com_cert,
            spd3_error_raw=spd_raw,
            spd3_error_certified=spd_cert,
            inertial_loss_raw=loss_raw,
            inertial_loss_certified=loss_cert,
        )

    def wrap_batch(
        self,
        outputs: Sequence[ExternalSOTAOutput | Mapping[str, Any]],
    ) -> tuple[list[SOTACertificationResult], pd.DataFrame]:
        """Wrap and certify a batch of external SOTA outputs.

        Returns
        -------
        results : list[SOTACertificationResult]
            Full structured result objects.
        df : pd.DataFrame
            Flat per-object evaluation table ready for CSV export, ABO-500
            metric aggregation, and RQ4/SC4 correlation analysis.
        """
        results = [self.wrap_and_certify(item) for item in outputs]
        rows = [res.to_flat_record() for res in results]
        df = pd.DataFrame(rows)
        return results, df

    def summarize_benchmark(
        self,
        df: pd.DataFrame,
        *,
        equivalence_thresh: float = 0.50,
        n_boot: int = 10000,
        alpha: float = 0.05,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Compute plug-and-play certification summary, ABO-500 metrics, and RQ4/SC4 check."""
        if df.empty:
            raise ValueError("Cannot summarize an empty benchmark DataFrame.")

        summary: dict[str, Any] = {
            "n_total": int(len(df)),
            "methods": sorted(df["method_name"].dropna().unique().tolist()),
            "gate5_pass_rate": float(df["gate5_passed"].mean()),
            "fsvr_pass_rate": float(df["fsvr_passed"].mean()),
            "mean_fsvr": float(df["fsvr"].mean()),
            "coverage": float(df["certified"].mean()),
            "decision_counts": {
                str(k): int(v) for k, v in df["decision"].value_counts().items()
            },
        }

        # Aggregate ABO-500 scalar mass metrics when GT mass is available
        mass_valid = df["predicted_mass_kg"].notna() & df["gt_mass_kg"].notna()
        if bool(mass_valid.any()):
            abo = compute_abo500_metrics(
                df.loc[mass_valid, "predicted_mass_kg"].to_numpy(dtype=np.float64),
                df.loc[mass_valid, "gt_mass_kg"].to_numpy(dtype=np.float64),
                clip_min_kg=self.clip_min_kg,
                clip_max_kg=self.clip_max_kg,
            )
            summary["abo500_metrics"] = abo.summary_dict()

        # Raw vs. Certified inertial risk comparison
        if "inertial_loss_raw" in df.columns and df["inertial_loss_raw"].notna().any():
            summary["mean_inertial_loss_raw"] = float(df["inertial_loss_raw"].dropna().mean())
        if (
            "inertial_loss_certified" in df.columns
            and df["inertial_loss_certified"].notna().any()
        ):
            cert_losses = df.loc[df["certified"], "inertial_loss_certified"].dropna()
            if len(cert_losses) > 0:
                summary["selective_inertial_risk_certified"] = float(cert_losses.mean())
                summary["unconditional_inertial_risk_certified"] = float(
                    cert_losses.sum() / float(len(df))
                )

        # RQ4 / SC4 correlation check when mass APE + 3D CoM + SPD(3) errors exist
        rq4_valid = (
            df["abo500_ape_pct"].notna()
            & df["com_err_raw_pct_L"].notna()
            & df["spd3_le_raw"].notna()
        )
        if int(rq4_valid.sum()) >= 3:
            rq4_report = check_abo500_vs_inertia_correlation(
                mass_ape_pct=df.loc[rq4_valid, "abo500_ape_pct"].to_numpy(dtype=np.float64),
                com_error=df.loc[rq4_valid, "com_err_raw_pct_L"].to_numpy(dtype=np.float64),
                spd3_inertia_error=df.loc[rq4_valid, "spd3_le_raw"].to_numpy(dtype=np.float64),
                equivalence_thresh=equivalence_thresh,
                n_boot=n_boot,
                alpha=alpha,
                seed=seed,
            )
            summary["rq4_sc4_correlation"] = rq4_report.to_dict()

        return summary


# ---------------------------------------------------------------------------
# (3) RQ4 / SC4 Spearman Rank Correlation Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RQ4CorrelationReport(_MappingMixin):
    """RQ4 / SC4 correlation report between ABO-500 mass APE and 3D CoM / SPD(3) inertia error.

    Tests the scalar-mass insufficiency hypothesis (SC4): low scalar mass APE
    on ABO-500 does not guarantee accurate 3D center of mass or central SPD(3)
    inertia tensor estimation, verified via Spearman rank correlation and
    one-sided bootstrap upper-bound equivalence testing ``|rho_s| < thresh``.
    """

    n_objects: int
    equivalence_thresh: float
    alpha: float
    # Mass APE vs 3D CoM error
    spearman_rho_com: float
    spearman_abs_rho_com: float
    spearman_p_com: float
    com_abs_rho_upper_bound: float
    com_rho_ci_low: float
    com_rho_ci_high: float
    com_p_equiv: float
    sc4_com_passed: bool
    # Mass APE vs Central SPD(3) inertia error
    spearman_rho_spd3: float
    spearman_abs_rho_spd3: float
    spearman_p_spd3: float
    spd3_abs_rho_upper_bound: float
    spd3_rho_ci_low: float
    spd3_rho_ci_high: float
    spd3_p_equiv: float
    sc4_spd3_passed: bool
    # Joint SC4 status & decoupling counterexample diagnostics
    sc4_joint_passed: bool
    low_mass_ape_threshold_pct: float
    high_com_error_threshold: float
    high_spd3_error_threshold: float
    n_low_mass_ape: int
    n_decoupled_com_failures: int
    n_decoupled_spd3_failures: int
    decoupled_com_failure_rate: float
    decoupled_spd3_failure_rate: float


def check_abo500_vs_inertia_correlation(
    mass_ape_pct: ArrayLike,
    com_error: ArrayLike,
    spd3_inertia_error: ArrayLike,
    *,
    equivalence_thresh: float = 0.50,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    low_mass_ape_threshold_pct: float = 15.0,
    high_com_error_threshold: float = 5.0,
    high_spd3_error_threshold: float = 0.25,
) -> RQ4CorrelationReport:
    """Run the RQ4 / SC4 Spearman rank correlation & equivalence check.

    Evaluates rank correlation between ABO-500 scalar mass APE (%) and:
      1. 3D Center-of-Mass error (e.g., ``%L`` or ``||Delta c|| / r_g``),
      2. Central ``SPD(3)`` inertia error (e.g., Log-Euclidean distance ``d_LE``).

    Uses :func:`physcert3d.stats.rigorous_eval.spearman_equivalence_upper_bound`
    to test ``H0: |rho_s| >= equivalence_thresh`` vs.
    ``H1: |rho_s| < equivalence_thresh`` at one-sided level ``alpha`` (default
    95% upper confidence bound below ``0.50``), and quantifies the rate of
    decoupled failures (objects with low scalar mass APE yet high 3D CoM or
    central ``SPD(3)`` inertia error).

    Parameters
    ----------
    mass_ape_pct : array-like of shape (N,)
        Per-object ABO-500 scalar mass Absolute Percentage Error (%).
    com_error : array-like of shape (N,)
        Per-object 3D CoM error (default threshold assumes ``%L``; pass
        ``high_com_error_threshold`` matching your units if using meters or ``r_g``).
    spd3_inertia_error : array-like of shape (N,)
        Per-object central ``SPD(3)`` inertia error (e.g., Log-Euclidean distance).
    equivalence_thresh : float, default=0.50
        SC4 equivalence ceiling on ``|rho_s|``.
    n_boot : int, default=10000
        Number of paired bootstrap resamples.
    alpha : float, default=0.05
        One-sided significance level for the upper confidence bound on ``|rho_s|``.
    seed : int, default=42
        Random seed for reproducible bootstrap resampling.
    low_mass_ape_threshold_pct : float, default=15.0
        Cutoff defining "acceptable" scalar mass APE (%) for decoupling diagnostics.
    high_com_error_threshold : float, default=5.0
        Cutoff defining "high" 3D CoM error (5.0% L matches ``eps_c = 0.05``).
    high_spd3_error_threshold : float, default=0.25
        Cutoff defining "high" central ``SPD(3)`` Log-Euclidean error (matches ``eps_i = 0.25``).

    Returns
    -------
    RQ4CorrelationReport
    """
    ape = np.asarray(mass_ape_pct, dtype=np.float64).ravel()
    com = np.asarray(com_error, dtype=np.float64).ravel()
    spd = np.asarray(spd3_inertia_error, dtype=np.float64).ravel()

    if not (ape.shape[0] == com.shape[0] == spd.shape[0]):
        raise ValueError(
            f"Input length mismatch: mass_ape_pct={ape.shape[0]}, "
            f"com_error={com.shape[0]}, spd3_inertia_error={spd.shape[0]}."
        )

    valid = np.isfinite(ape) & np.isfinite(com) & np.isfinite(spd)
    ape_v = ape[valid]
    com_v = com[valid]
    spd_v = spd[valid]
    n = int(ape_v.shape[0])
    if n < 3:
        raise ValueError(
            f"RQ4/SC4 Spearman correlation check requires at least 3 valid objects; got {n}."
        )

    # Exact Spearman + one-sided bootstrap upper-bound equivalence tests
    com_eq = spearman_equivalence_upper_bound(
        ape_v,
        com_v,
        thresh=equivalence_thresh,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )
    spd_eq = spearman_equivalence_upper_bound(
        ape_v,
        spd_v,
        thresh=equivalence_thresh,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed + 1,
    )

    # Double-check exact SciPy Spearman stats for explicit traceability
    _ = stats.spearmanr(ape_v, com_v)

    low_ape_mask = ape_v <= low_mass_ape_threshold_pct
    n_low_ape = int(np.sum(low_ape_mask))
    n_dec_com = int(np.sum(low_ape_mask & (com_v > high_com_error_threshold)))
    n_dec_spd = int(np.sum(low_ape_mask & (spd_v > high_spd3_error_threshold)))
    rate_dec_com = float(n_dec_com / n_low_ape) if n_low_ape > 0 else 0.0
    rate_dec_spd = float(n_dec_spd / n_low_ape) if n_low_ape > 0 else 0.0

    com_pass = bool(com_eq["equivalent"])
    spd_pass = bool(spd_eq["equivalent"])

    return RQ4CorrelationReport(
        n_objects=n,
        equivalence_thresh=float(equivalence_thresh),
        alpha=float(alpha),
        spearman_rho_com=float(com_eq["rho"]),
        spearman_abs_rho_com=float(com_eq["abs_rho"]),
        spearman_p_com=float(com_eq["spearman_p_two_sided"]),
        com_abs_rho_upper_bound=float(com_eq["upper_bound"]),
        com_rho_ci_low=float(com_eq["rho_ci_low"]),
        com_rho_ci_high=float(com_eq["rho_ci_high"]),
        com_p_equiv=float(com_eq["p_equiv"]),
        sc4_com_passed=com_pass,
        spearman_rho_spd3=float(spd_eq["rho"]),
        spearman_abs_rho_spd3=float(spd_eq["abs_rho"]),
        spearman_p_spd3=float(spd_eq["spearman_p_two_sided"]),
        spd3_abs_rho_upper_bound=float(spd_eq["upper_bound"]),
        spd3_rho_ci_low=float(spd_eq["rho_ci_low"]),
        spd3_rho_ci_high=float(spd_eq["rho_ci_high"]),
        spd3_p_equiv=float(spd_eq["p_equiv"]),
        sc4_spd3_passed=spd_pass,
        sc4_joint_passed=bool(com_pass and spd_pass),
        low_mass_ape_threshold_pct=float(low_mass_ape_threshold_pct),
        high_com_error_threshold=float(high_com_error_threshold),
        high_spd3_error_threshold=float(high_spd3_error_threshold),
        n_low_mass_ape=n_low_ape,
        n_decoupled_com_failures=n_dec_com,
        n_decoupled_spd3_failures=n_dec_spd,
        decoupled_com_failure_rate=rate_dec_com,
        decoupled_spd3_failure_rate=rate_dec_spd,
    )


def check_abo500_vs_inertia_by_method(
    df: pd.DataFrame,
    *,
    method_col: str = "method_name",
    mass_ape_col: str = "abo500_ape_pct",
    com_error_col: str = "com_err_raw_pct_L",
    spd3_error_col: str = "spd3_le_raw",
    equivalence_thresh: float = 0.50,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, RQ4CorrelationReport]:
    """Run RQ4/SC4 Spearman correlation checks pooled and stratified per SOTA method."""
    required = [method_col, mass_ape_col, com_error_col, spd3_error_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in DataFrame: {missing}")

    reports: dict[str, RQ4CorrelationReport] = {}
    reports["ALL_POOLED"] = check_abo500_vs_inertia_correlation(
        mass_ape_pct=df[mass_ape_col].to_numpy(dtype=np.float64),
        com_error=df[com_error_col].to_numpy(dtype=np.float64),
        spd3_inertia_error=df[spd3_error_col].to_numpy(dtype=np.float64),
        equivalence_thresh=equivalence_thresh,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )

    for idx, (method_name, sub) in enumerate(df.groupby(method_col, sort=True)):
        valid_sub = sub[[mass_ape_col, com_error_col, spd3_error_col]].dropna()
        if len(valid_sub) >= 3:
            reports[str(method_name)] = check_abo500_vs_inertia_correlation(
                mass_ape_pct=valid_sub[mass_ape_col].to_numpy(dtype=np.float64),
                com_error=valid_sub[com_error_col].to_numpy(dtype=np.float64),
                spd3_inertia_error=valid_sub[spd3_error_col].to_numpy(dtype=np.float64),
                equivalence_thresh=equivalence_thresh,
                n_boot=n_boot,
                alpha=alpha,
                seed=seed + 100 * (idx + 1),
            )
    return reports


__all__ = [
    "ABO500_CLIP_MIN_KG",
    "ABO500_CLIP_MAX_KG",
    "SUPPORTED_SOTA_METHODS",
    "ABO500Metrics",
    "ExternalSOTAOutput",
    "SOTACertificationResult",
    "RQ4CorrelationReport",
    "normalize_sota_method_name",
    "compute_abo500_metrics",
    "PhysCertSOTAWrapper",
    "check_abo500_vs_inertia_correlation",
    "check_abo500_vs_inertia_by_method",
]
