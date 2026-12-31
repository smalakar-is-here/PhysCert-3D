"""Exact polyhedral & voxel mass properties, central SPD(3) inertia metrics,
Sim(3) scaling verification, and robotics stability/grasp proxies.

Pure NumPy / SciPy implementation for PhysCert3D.

References
----------
- Mirtich, B. (1996). Fast and Accurate Computation of Polyhedral Mass
  Properties. Journal of Graphics Tools, 1(2), 31-50.
- Arsigny, V., Fillard, P., Pennec, X., & Ayache, N. (2006). Log-Euclidean
  metrics for fast and simple calculus on diffusion tensors. Magnetic
  Resonance in Medicine, 56(2), 411-421.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import ConvexHull

STANDARD_GRAVITY_MPS2: float = 9.80665
_EPS_VOL: float = 1e-18
_EPS_NORM: float = 1e-15


# ---------------------------------------------------------------------------
# Dict-compatible result dataclasses
# ---------------------------------------------------------------------------


class _MappingMixin:
    """Provides read-only mapping access on dataclasses for interoperability."""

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


@dataclass(frozen=True)
class MassProperties(_MappingMixin):
    """Rigid-body mass properties with central inertia strictly about CoM."""

    signed_volume: float
    volume: float
    mass: float
    com: NDArray[np.float64]
    inertia: NDArray[np.float64]
    radius_of_gyration: float
    is_inverted: bool = False


@dataclass(frozen=True)
class CentralSPD3Error(_MappingMixin):
    """Decomposed error between two central inertia tensors in SPD(3)."""

    log_euclidean_dist: float
    scale_log_error: float
    scale_log_error_frob: float
    scale_normalized_eig_log_ratios: NDArray[np.float64]
    shape_error: float
    eig_log_error: float
    so3_geodesic_error_rad: float
    so3_geodesic_error_deg: float
    per_axis_angle_rad: NDArray[np.float64]
    well_separated_axes: tuple[int, ...]
    n_well_separated_axes: int
    gt_eig_ratios: tuple[float, float]
    symmetry_regime: str
    deviatoric_log_euclidean_dist: float = 0.0
    specific_log_euclidean_dist: float | None = None
    normalize_mode: str = "raw"
    is_physical_hat: bool = True
    is_physical_gt: bool = True


@dataclass(frozen=True)
class CoMMetrics(_MappingMixin):
    """Center-of-mass localization error metrics."""

    euclidean_m: float
    euclidean_mm: float
    pct_L: float
    gyration_normalized: float
    mahalanobis_principal: float = float("nan")


@dataclass(frozen=True)
class Sim3ScaleResult(_MappingMixin):
    """Scaled mass properties and Sim(3) scaling-law verification."""

    scale: float
    V_scaled: float
    m_scaled: float
    c_scaled: NDArray[np.float64]
    I_scaled: NDArray[np.float64]
    r_g_sq: float
    r_g_sq_scaled: float
    specific_inertia: NDArray[np.float64]
    specific_inertia_scaled: NDArray[np.float64]
    s3_volume_ratio: float
    s3_mass_ratio: float
    s5_inertia_ratio: float
    s2_rg_sq_ratio: float
    s2_specific_inertia_ratio: float
    laws_verified: bool


@dataclass(frozen=True)
class StaticTippingMarginResult(_MappingMixin):
    """Static tipping margin and height-aware critical tilt-angle proxy comparison."""

    margin_hat: float
    margin_gt: float
    margin_error: float
    abs_margin_error: float
    abs_margin_error_mm: float
    stable_hat: bool
    stable_gt: bool
    stability_mismatch: bool
    height_hat_m: float = float("nan")
    height_gt_m: float = float("nan")
    critical_tilt_hat_deg: float = float("nan")
    critical_tilt_gt_deg: float = float("nan")
    critical_tilt_error_deg: float = float("nan")
    abs_critical_tilt_error_deg: float = float("nan")
    critical_accel_hat_mps2: float = float("nan")
    critical_accel_gt_mps2: float = float("nan")


@dataclass(frozen=True)
class AntipodalGraspTorqueResult(_MappingMixin):
    """Quasi-static antipodal grasp gravitational torque proxy comparison."""

    torque_hat: NDArray[np.float64]
    torque_gt: NDArray[np.float64]
    torque_hat_norm: float
    torque_gt_norm: float
    torque_error_vec: NDArray[np.float64]
    torque_error_norm: float
    torque_mag_error: float
    relative_torque_error: float
    mass_mode: str = "oracle_mass_com_isolated"
    mass_hat: float = float("nan")
    mass_gt: float = float("nan")
    normalized_torque_error: float = float("nan")
    com_isolated_torque_error_norm: float = float("nan")


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _as_vec3(x: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _satisfies_inertia_triangle_inequality(
    eigvals: NDArray[np.float64],
    tol: float = 1e-5,
) -> bool:
    """Check physical rigid-body realizability (P_phys subset SPD(3)):
    sorted principal moments must satisfy lambda_0 + lambda_1 >= lambda_2 * (1 - tol),
    equivalently positive-semidefinite second-moment matrix Sigma = 0.5*tr(I)*I_3 - I >= 0.
    """
    return bool(eigvals[0] + eigvals[1] >= eigvals[2] * (1.0 - tol))


def _as_spd3(
    mat: ArrayLike,
    name: str,
    *,
    check_triangle_inequality: bool = False,
    triangle_tol: float = 1e-5,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate a 3x3 symmetric positive definite matrix and return (sym, eigvals, eigvecs).

    When ``check_triangle_inequality=True``, additionally enforces the rigid-body
    principal-moment triangle inequality ``lam[0] + lam[1] >= lam[2] * (1 - triangle_tol)``
    defining the physically realizable inertia cone ``P_phys subset SPD(3)``.
    """
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    if not np.allclose(arr, arr.T, rtol=1e-5, atol=1e-8):
        raise ValueError(f"{name} is not symmetric.")
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if np.any(eigvals <= 0.0):
        raise ValueError(
            f"{name} is not strictly positive definite (min eigenvalue={eigvals[0]:.3e})."
        )
    if check_triangle_inequality and not _satisfies_inertia_triangle_inequality(
        eigvals, tol=triangle_tol
    ):
        raise ValueError(
            f"{name} violates rigid-body triangle inequality P_phys: "
            f"lam0+lam1={eigvals[0] + eigvals[1]:.6e} < lam2={eigvals[2]:.6e}."
        )
    # Enforce proper rotation det(Q) = +1 so Q in SO(3).
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs = eigvecs.copy()
        eigvecs[:, 0] *= -1.0
    return sym, eigvals, eigvecs


def is_physically_realizable_inertia(mat: ArrayLike, tol: float = 1e-5) -> bool:
    """Return True iff ``mat`` lies in the physically realizable inertia cone P_phys."""
    try:
        _, eigvals, _ = _as_spd3(mat, "inertia", check_triangle_inequality=True, triangle_tol=tol)
        return _satisfies_inertia_triangle_inequality(eigvals, tol=tol)
    except ValueError:
        return False


def compute_specific_inertia(inertia: ArrayLike, mass: float) -> NDArray[np.float64]:
    """Compute unit-mass (specific) central inertia tensor I_tilde = I / m (m^2).

    Strictly invariant to uniform reference density rho_bar in Mode A while
    preserving Sim(3) s^2 metric scale sensitivity.
    """
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"mass must be positive and finite, got {mass}.")
    sym, _, _ = _as_spd3(inertia, "inertia")
    return sym / float(mass)


def _radius_of_gyration_from_inertia(inertia: NDArray[np.float64], mass: float) -> float:
    """3D RMS radius of gyration r_g = sqrt(tr(I) / (2 * m))."""
    tr = float(np.trace(inertia))
    if mass <= 0.0 or tr < 0.0:
        raise ValueError(f"Invalid mass ({mass}) or inertia trace ({tr}).")
    return float(np.sqrt(max(tr, 0.0) / (2.0 * mass)))


# ---------------------------------------------------------------------------
# (1) Exact Mirtich (1996) closed-form polyhedral mass properties
# ---------------------------------------------------------------------------


def compute_polyhedral_inertia(
    vertices: ArrayLike,
    faces: ArrayLike,
    density: float = 1000.0,
) -> MassProperties:
    """Compute exact closed-form polyhedral mass properties via Mirtich (1996).

    Implements Mirtich's projection-based surface-to-volume divergence theorem
    integrals in vectorized float64 arithmetic. Vertices are shifted by their
    mean prior to integration to eliminate catastrophic cancellation for meshes
    far from the world origin, and the inertia tensor is translated strictly to
    the mesh's own center of mass via the parallel axis theorem.

    Parameters
    ----------
    vertices : array-like of shape (V, 3)
        3D vertex coordinates in meters.
    faces : array-like of shape (F, 3)
        Integer triangle vertex indices (outward CCW winding gives positive
        signed volume).
    density : float, default=1000.0
        Uniform material density in kg/m^3 (must be strictly positive).

    Returns
    -------
    MassProperties
        Dataclass (also supporting dict-style indexing) containing
        ``signed_volume``, ``volume``, ``mass``, ``com`` (3,), ``inertia``
        (3, 3) strictly about ``com``, ``radius_of_gyration``, and
        ``is_inverted``.
    """
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError(f"density must be positive and finite, got {density}.")

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 4:
        raise ValueError(f"vertices must have shape (V>=4, 3), got {verts.shape}.")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 4:
        raise ValueError(f"faces must have shape (F>=4, 3), got {tris.shape}.")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices contain non-finite values.")
    if np.any(tris < 0) or np.any(tris >= verts.shape[0]):
        raise ValueError("faces contain out-of-range vertex indices.")

    # Shift to vertex centroid for origin-invariant numerical stability.
    ref_origin = np.mean(verts, axis=0)
    v_shifted = verts - ref_origin

    p0 = v_shifted[tris[:, 0]]
    p1 = v_shifted[tris[:, 1]]
    p2 = v_shifted[tris[:, 2]]

    # Face outward unit normals and plane offsets: n . x + w = 0.
    cross = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(cross, axis=1)
    valid = norms > _EPS_NORM
    if not np.any(valid):
        raise ValueError("All triangles are degenerate (zero area).")

    p0 = p0[valid]
    p1 = p1[valid]
    p2 = p2[valid]
    n = cross[valid] / norms[valid, None]
    w = -np.einsum("ij,ij->i", n, p0)

    # Choose projection axis gamma = argmax(|nx|, |ny|, |nz|) per face.
    gamma = np.argmax(np.abs(n), axis=1)
    alpha = (gamma + 1) % 3
    beta = (gamma + 2) % 3

    n_faces = n.shape[0]
    face_idx = np.arange(n_faces)

    na = n[face_idx, alpha]
    nb = n[face_idx, beta]
    nc = n[face_idx, gamma]

    # Gather 2D projected triangle vertices (a_k, b_k) for k in {0, 1, 2}.
    tri_pts = np.stack((p0, p1, p2), axis=1)  # (F, 3, 3)
    a_verts = tri_pts[face_idx[:, None], np.arange(3)[None, :], alpha[:, None]]  # (F, 3)
    b_verts = tri_pts[face_idx[:, None], np.arange(3)[None, :], beta[:, None]]   # (F, 3)

    # Directed edges (k -> (k+1) % 3) in the (alpha, beta) projection plane.
    a0 = a_verts
    b0 = b_verts
    a1 = np.roll(a_verts, -1, axis=1)
    b1 = np.roll(b_verts, -1, axis=1)

    da = a1 - a0
    db = b1 - b0

    a0_2 = a0 * a0
    a0_3 = a0_2 * a0
    a0_4 = a0_3 * a0
    b0_2 = b0 * b0
    b0_3 = b0_2 * b0
    b0_4 = b0_3 * b0

    a1_2 = a1 * a1
    a1_3 = a1_2 * a1
    b1_2 = b1 * b1
    b1_3 = b1_2 * b1

    C1 = a1 + a0
    Ca = a1 * C1 + a0_2
    Caa = a1 * Ca + a0_3
    Caaa = a1 * Caa + a0_4

    Cb = b1 * (b1 + b0) + b0_2
    Cbb = b1 * Cb + b0_3
    Cbbb = b1 * Cbb + b0_4

    Cab = 3.0 * a1_2 + 2.0 * a1 * a0 + a0_2
    Kab = a1_2 + 2.0 * a1 * a0 + 3.0 * a0_2

    Caab = a0 * Cab + 4.0 * a1_3
    Kaab = a1 * Kab + 4.0 * a0_3

    Cabb = 4.0 * b1_3 + 3.0 * b1_2 * b0 + 2.0 * b1 * b0_2 + b0_3
    Kabb = b1_3 + 2.0 * b1_2 * b0 + 3.0 * b1 * b0_2 + 4.0 * b0_3

    # Mirtich Step 1: Projection integrals over each 2D projected face.
    P1 = 0.5 * np.sum(db * C1, axis=1)
    Pa = (1.0 / 6.0) * np.sum(db * Ca, axis=1)
    Paa = (1.0 / 12.0) * np.sum(db * Caa, axis=1)
    Paaa = (1.0 / 20.0) * np.sum(db * Caaa, axis=1)

    Pb = (-1.0 / 6.0) * np.sum(da * Cb, axis=1)
    Pbb = (-1.0 / 12.0) * np.sum(da * Cbb, axis=1)
    Pbbb = (-1.0 / 20.0) * np.sum(da * Cbbb, axis=1)

    Pab = (1.0 / 24.0) * np.sum(db * (b1 * Cab + b0 * Kab), axis=1)
    Paab = (1.0 / 60.0) * np.sum(db * (b1 * Caab + b0 * Kaab), axis=1)
    Pabb = (-1.0 / 60.0) * np.sum(da * (a1 * Cabb + a0 * Kabb), axis=1)

    # Mirtich Step 2: Face integrals lifted back to 3D face plane.
    k1 = 1.0 / nc
    k2 = k1 * k1
    k3 = k2 * k1
    k4 = k3 * k1

    na2 = na * na
    nb2 = nb * nb
    w2 = w * w

    Fa = k1 * Pa
    Fb = k1 * Pb
    Fc = -k2 * (na * Pa + nb * Pb + w * P1)

    Faa = k1 * Paa
    Fbb = k1 * Pbb
    Fcc = k3 * (
        na2 * Paa
        + 2.0 * na * nb * Pab
        + nb2 * Pbb
        + w * (2.0 * (na * Pa + nb * Pb) + w * P1)
    )

    Faaa = k1 * Paaa
    Fbbb = k1 * Pbbb
    Fccc = -k4 * (
        na2 * na * Paaa
        + 3.0 * na2 * nb * Paab
        + 3.0 * na * nb2 * Pabb
        + nb2 * nb * Pbbb
        + 3.0 * w * (na2 * Paa + 2.0 * na * nb * Pab + nb2 * Pbb)
        + w2 * (3.0 * (na * Pa + nb * Pb) + w * P1)
    )

    Faab = k1 * Paab
    Fbbc = -k2 * (na * Pabb + nb * Pbbb + w * Pbb)
    Fcca = k3 * (
        na2 * Paaa
        + 2.0 * na * nb * Paab
        + nb2 * Pabb
        + w * (2.0 * (na * Paa + nb * Pab) + w * Pa)
    )

    # Mirtich Step 3: Volume integrals via divergence theorem.
    f_x = np.where(alpha == 0, Fa, np.where(beta == 0, Fb, Fc))
    T0 = float(np.sum(n[:, 0] * f_x))

    T1 = np.zeros(3, dtype=np.float64)
    T2 = np.zeros(3, dtype=np.float64)
    Tp = np.zeros(3, dtype=np.float64)

    np.add.at(T1, alpha, na * Faa)
    np.add.at(T1, beta, nb * Fbb)
    np.add.at(T1, gamma, nc * Fcc)

    np.add.at(T2, alpha, na * Faaa)
    np.add.at(T2, beta, nb * Fbbb)
    np.add.at(T2, gamma, nc * Fccc)

    np.add.at(Tp, alpha, na * Faab)
    np.add.at(Tp, beta, nb * Fbbc)
    np.add.at(Tp, gamma, nc * Fcca)

    T1 *= 0.5
    T2 /= 3.0
    Tp *= 0.5

    signed_volume = T0
    if abs(signed_volume) <= _EPS_VOL:
        raise ValueError(
            f"Polyhedron has near-zero signed volume ({signed_volume:.3e}); "
            "mesh may be open or degenerate."
        )

    is_inverted = signed_volume < 0.0
    orient_sign = -1.0 if is_inverted else 1.0

    volume = abs(signed_volume)
    mass = float(density * volume)

    # CoM in shifted frame (signs of T1 and T0 cancel for inverted meshes).
    com_shifted = T1 / signed_volume
    com_world = com_shifted + ref_origin

    # Second moments about shifted origin (positive-orientation signed).
    T2_pos = orient_sign * T2
    Tp_pos = orient_sign * Tp

    I_origin = np.array(
        [
            [density * (T2_pos[1] + T2_pos[2]), -density * Tp_pos[0], -density * Tp_pos[2]],
            [-density * Tp_pos[0], density * (T2_pos[2] + T2_pos[0]), -density * Tp_pos[1]],
            [-density * Tp_pos[2], -density * Tp_pos[1], density * (T2_pos[0] + T2_pos[1])],
        ],
        dtype=np.float64,
    )

    # Parallel axis theorem: translate strictly to the mesh's own CoM.
    cx, cy, cz = com_shifted
    I_central = I_origin.copy()
    I_central[0, 0] -= mass * (cy * cy + cz * cz)
    I_central[1, 1] -= mass * (cz * cz + cx * cx)
    I_central[2, 2] -= mass * (cx * cx + cy * cy)
    I_central[0, 1] += mass * cx * cy
    I_central[1, 0] = I_central[0, 1]
    I_central[1, 2] += mass * cy * cz
    I_central[2, 1] = I_central[1, 2]
    I_central[2, 0] += mass * cz * cx
    I_central[0, 2] = I_central[2, 0]
    I_central = 0.5 * (I_central + I_central.T)
    try:
        I_central, _, _ = _as_spd3(
            I_central, "I_central", check_triangle_inequality=True, triangle_tol=1e-4
        )
    except ValueError as exc:
        raise ValueError(
            f"Polyhedral integration produced non-physical central inertia ({exc}); "
            "mesh may be open, self-intersecting, or degenerate."
        ) from exc

    r_g = _radius_of_gyration_from_inertia(I_central, mass)

    return MassProperties(
        signed_volume=float(signed_volume),
        volume=float(volume),
        mass=mass,
        com=com_world,
        inertia=I_central,
        radius_of_gyration=r_g,
        is_inverted=is_inverted,
    )


# ---------------------------------------------------------------------------
# (2) Heterogeneous voxel-grid inertia integration (Mode B1, e.g. 128^3)
# ---------------------------------------------------------------------------


def compute_voxel_heterogeneous_inertia(
    grid_points: ArrayLike,
    voxel_size: float | ArrayLike,
    densities: ArrayLike,
) -> MassProperties:
    """Compute exact mass properties for a heterogeneous 3D voxel density field.

    Designed for large dense grids (e.g., 128^3 Mode B1 integration). Filters
    out zero-density voxels before accumulation and includes both the parallel-
    axis contribution and each cuboidal voxel's exact self-inertia about its
    center so that uniform voxelized solids match continuum integrals exactly.

    Parameters
    ----------
    grid_points : array-like of shape (..., 3)
        Voxel center coordinates in meters (either flattened ``(N, 3)`` or
        3D grid ``(Nx, Ny, Nz, 3)``).
    voxel_size : float or array-like of shape (3,)
        Isotropic voxel edge length ``h`` or anisotropic ``(hx, hy, hz)`` in
        meters.
    densities : array-like of shape (...)
        Per-voxel mass densities in kg/m^3 matching the leading dimensions of
        ``grid_points`` (must be non-negative).

    Returns
    -------
    MassProperties
        Exact mass, occupied volume, CoM, central 3x3 inertia tensor about CoM,
        and radius of gyration.
    """
    pts = np.asarray(grid_points, dtype=np.float64)
    if pts.ndim < 2 or pts.shape[-1] != 3:
        raise ValueError(f"grid_points must end with dimension 3, got shape {pts.shape}.")
    pts_flat = pts.reshape(-1, 3)

    rho = np.asarray(densities, dtype=np.float64).reshape(-1)
    if rho.shape[0] != pts_flat.shape[0]:
        raise ValueError(
            f"densities count ({rho.shape[0]}) does not match grid_points ({pts_flat.shape[0]})."
        )
    if not np.all(np.isfinite(rho)):
        raise ValueError("densities contain non-finite values.")
    if np.any(rho < 0.0):
        raise ValueError("densities must be non-negative.")

    vs = np.asarray(voxel_size, dtype=np.float64)
    if vs.ndim == 0:
        hx = hy = hz = float(vs)
    elif vs.shape == (3,):
        hx, hy, hz = float(vs[0]), float(vs[1]), float(vs[2])
    else:
        raise ValueError(f"voxel_size must be a scalar or shape (3,), got {vs.shape}.")
    if not (np.isfinite(hx) and np.isfinite(hy) and np.isfinite(hz)) or min(hx, hy, hz) <= 0.0:
        raise ValueError(f"voxel_size must be strictly positive and finite, got {voxel_size}.")

    occ_mask = rho > 0.0
    n_occ = int(np.count_nonzero(occ_mask))
    if n_occ == 0:
        raise ValueError("No voxels have positive density.")

    occ_pts = pts_flat[occ_mask]
    if not np.all(np.isfinite(occ_pts)):
        raise ValueError("Occupied grid_points contain non-finite values.")
    occ_rho = rho[occ_mask]

    voxel_vol = hx * hy * hz
    volume = float(n_occ * voxel_vol)
    voxel_masses = occ_rho * voxel_vol
    total_mass = float(np.sum(voxel_masses))

    # Center of mass via mass-weighted average.
    com = (voxel_masses @ occ_pts) / total_mass

    # Parallel-axis contribution: sum_i m_i (||r_i||^2 I_3 - r_i r_i^T).
    rel = occ_pts - com  # (K, 3)
    second_moment = rel.T @ (voxel_masses[:, None] * rel)  # (3, 3) via BLAS dgemm
    I_pat = np.trace(second_moment) * np.eye(3, dtype=np.float64) - second_moment

    # Exact cuboidal voxel self-inertia: (M / 12) * diag(hy^2+hz^2, hz^2+hx^2, hx^2+hy^2).
    I_self = (total_mass / 12.0) * np.diag(
        [hy * hy + hz * hz, hz * hz + hx * hx, hx * hx + hy * hy]
    )

    I_central = 0.5 * ((I_pat + I_self) + (I_pat + I_self).T)
    I_central, _, _ = _as_spd3(
        I_central, "I_central", check_triangle_inequality=True, triangle_tol=1e-4
    )
    r_g = _radius_of_gyration_from_inertia(I_central, total_mass)

    return MassProperties(
        signed_volume=volume,
        volume=volume,
        mass=total_mass,
        com=com,
        inertia=I_central,
        radius_of_gyration=r_g,
        is_inverted=False,
    )


def compute_blended_voxel_inertia(
    grid_points: ArrayLike,
    voxel_size: float | ArrayLike,
    densities_mode_b1: ArrayLike,
    gamma: float,
    mode_a_density: float = 1000.0,
) -> MassProperties:
    """Compute physically realizable shrunk inertia via convex density-field blending.

    Evaluates ``rho_gamma(x) = (1 - gamma) * mode_a_density + gamma * rho_b1(x)``
    over occupied voxels (``densities_mode_b1 > 0``) for ``gamma in [0, 1]``.
    Because ``rho_gamma >= 0`` everywhere, the resulting central inertia tensor
    is strictly guaranteed to lie in ``P_phys subset SPD(3)`` and remain
    consistent with its own CoM (unlike naive matrix averaging about mismatched CoMs).
    """
    if not np.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be finite and in [0, 1], got {gamma}.")
    if not np.isfinite(mode_a_density) or mode_a_density <= 0.0:
        raise ValueError(f"mode_a_density must be positive and finite, got {mode_a_density}.")

    rho_b1 = np.asarray(densities_mode_b1, dtype=np.float64)
    if np.any(rho_b1 < 0.0) or not np.all(np.isfinite(rho_b1)):
        raise ValueError("densities_mode_b1 must be finite and non-negative.")

    occ = rho_b1 > 0.0
    rho_blended = np.zeros_like(rho_b1, dtype=np.float64)
    rho_blended[occ] = (1.0 - float(gamma)) * float(mode_a_density) + float(gamma) * rho_b1[occ]
    return compute_voxel_heterogeneous_inertia(
        grid_points=grid_points,
        voxel_size=voxel_size,
        densities=rho_blended,
    )


# ---------------------------------------------------------------------------
# (3) Central SPD(3) inertia error decomposition
# ---------------------------------------------------------------------------

# The 4 proper sign-flip diagonals in SO(3) (Klein four-group V_4).
_PROPER_SIGN_FLIPS = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
)


def decompose_central_spd3_error(
    I_hat: ArrayLike,
    I_gt: ArrayLike,
    eig_sep_thresh: float = 1.15,
    *,
    mass_hat: float | None = None,
    mass_gt: float | None = None,
    normalize_mode: str = "raw",
    check_physical: bool = False,
) -> CentralSPD3Error:
    """Decompose central inertia error on SPD(3) into Log-Euclidean, shape,
    scale, and symmetry-aware geodesic SO(3) principal-axis components.

    Parameters
    ----------
    I_hat : array-like of shape (3, 3)
        Estimated central inertia tensor in SPD(3).
    I_gt : array-like of shape (3, 3)
        Ground-truth central inertia tensor in SPD(3).
    eig_sep_thresh : float, default=1.15
        Minimum adjacent eigenvalue ratio ``lambda_{k+1} / lambda_k`` in
        ``I_gt`` required for a principal axis to be considered well-separated
        (must be > 1.0).
    mass_hat, mass_gt : float, optional
        Object masses in kg. When both are provided, ``specific_log_euclidean_dist``
        is computed on unit-mass specific inertia ``I_tilde = I / m`` (strictly
        invariant to arbitrary uniform Mode A reference density ``rho_bar`` while
        preserving Sim(3) ``s^2`` metric scale sensitivity).
    normalize_mode : {"raw", "specific", "deviatoric"}, default="raw"
        Controls which tensor enters the primary ``log_euclidean_dist``:
        - ``"raw"``: raw central tensors ``I_hat``, ``I_gt`` (Stage 3 full-mass).
        - ``"specific"``: unit-mass tensors ``I_hat / mass_hat``, ``I_gt / mass_gt``
          (Stage 2 Mode A geometric certification; requires ``mass_hat`` & ``mass_gt``).
        - ``"deviatoric"``: determinant-normalized tensors ``I / det(I)^(1/3)``
          (strictly invariant to both uniform density and isotropic scale).
    check_physical : bool, default=False
        If True, raises ``ValueError`` if either tensor violates the rigid-body
        principal-moment triangle inequality ``lam_0 + lam_1 >= lam_2`` (P_phys).
    """
    if not np.isfinite(eig_sep_thresh) or eig_sep_thresh <= 1.0:
        raise ValueError(f"eig_sep_thresh must be > 1.0 and finite, got {eig_sep_thresh}.")
    if normalize_mode not in ("raw", "specific", "deviatoric"):
        raise ValueError(
            f"normalize_mode must be 'raw', 'specific', or 'deviatoric', got {normalize_mode!r}."
        )

    sym_hat, lam_hat_raw, Q_hat = _as_spd3(
        I_hat, "I_hat", check_triangle_inequality=check_physical
    )
    sym_gt, lam_gt_raw, Q_gt = _as_spd3(
        I_gt, "I_gt", check_triangle_inequality=check_physical
    )
    is_phys_hat = _satisfies_inertia_triangle_inequality(lam_hat_raw)
    is_phys_gt = _satisfies_inertia_triangle_inequality(lam_gt_raw)

    specific_le_dist: float | None = None
    if mass_hat is not None or mass_gt is not None:
        if mass_hat is None or mass_gt is None:
            raise ValueError("Both mass_hat and mass_gt must be provided together.")
        if not np.isfinite(mass_hat) or mass_hat <= 0.0:
            raise ValueError(f"mass_hat must be positive and finite, got {mass_hat}.")
        if not np.isfinite(mass_gt) or mass_gt <= 0.0:
            raise ValueError(f"mass_gt must be positive and finite, got {mass_gt}.")
        log_spec_hat = (Q_hat * np.log(lam_hat_raw / float(mass_hat))[None, :]) @ Q_hat.T
        log_spec_gt = (Q_gt * np.log(lam_gt_raw / float(mass_gt))[None, :]) @ Q_gt.T
        specific_le_dist = float(np.linalg.norm(log_spec_hat - log_spec_gt, ord="fro"))

    if normalize_mode == "specific":
        if specific_le_dist is None or mass_hat is None or mass_gt is None:
            raise ValueError(
                "normalize_mode='specific' requires positive finite mass_hat and mass_gt."
            )
        lam_hat = lam_hat_raw / float(mass_hat)
        lam_gt = lam_gt_raw / float(mass_gt)
    elif normalize_mode == "deviatoric":
        lam_hat = lam_hat_raw / float(np.prod(lam_hat_raw) ** (1.0 / 3.0))
        lam_gt = lam_gt_raw / float(np.prod(lam_gt_raw) ** (1.0 / 3.0))
    else:
        lam_hat = lam_hat_raw
        lam_gt = lam_gt_raw

    log_lam_hat = np.log(lam_hat)
    log_lam_gt = np.log(lam_gt)

    # Exact symmetric matrix logarithms via eigendecomposition.
    log_I_hat = (Q_hat * log_lam_hat[None, :]) @ Q_hat.T
    log_I_gt = (Q_gt * log_lam_gt[None, :]) @ Q_gt.T
    log_euclidean_dist = float(np.linalg.norm(log_I_hat - log_I_gt, ord="fro"))

    # Isotropic log-scale and scale-normalized (deviatoric) eigenvalue log-ratios.
    mean_log_hat = float(np.mean(log_lam_hat))
    mean_log_gt = float(np.mean(log_lam_gt))
    scale_log_error = mean_log_hat - mean_log_gt
    scale_log_error_frob = float(np.sqrt(3.0) * abs(scale_log_error))

    norm_log_hat = log_lam_hat - mean_log_hat
    norm_log_gt = log_lam_gt - mean_log_gt
    dev_log_I_hat = (Q_hat * norm_log_hat[None, :]) @ Q_hat.T
    dev_log_I_gt = (Q_gt * norm_log_gt[None, :]) @ Q_gt.T
    deviatoric_le_dist = float(np.linalg.norm(dev_log_I_hat - dev_log_I_gt, ord="fro"))

    scale_norm_ratios = norm_log_hat - norm_log_gt
    shape_error = float(np.linalg.norm(scale_norm_ratios))
    eig_log_error = float(np.linalg.norm(log_lam_hat - log_lam_gt))

    # Well-separated principal axes determined strictly from ground truth I_gt.
    r21 = float(lam_gt[1] / lam_gt[0])
    r32 = float(lam_gt[2] / lam_gt[1])
    sep_01 = r21 >= eig_sep_thresh
    sep_12 = r32 >= eig_sep_thresh

    well_sep_list: list[int] = []
    if sep_01:
        well_sep_list.append(0)
    if sep_01 and sep_12:
        well_sep_list.append(1)
    if sep_12:
        well_sep_list.append(2)
    well_separated_axes = tuple(well_sep_list)
    n_sep = len(well_separated_axes)

    per_axis_angle = np.full(3, np.nan, dtype=np.float64)
    for k in well_separated_axes:
        dot_abs = float(np.clip(abs(np.dot(Q_gt[:, k], Q_hat[:, k])), 0.0, 1.0))
        per_axis_angle[k] = float(np.arccos(dot_abs))

    if n_sep == 3:
        symmetry_regime = "asymmetric"
        # Exact SO(3) geodesic distance modulo proper eigenvector sign flips.
        R_rel = Q_gt.T @ Q_hat
        diag_R = np.diag(R_rel)
        traces = _PROPER_SIGN_FLIPS @ diag_R
        cos_angles = np.clip(0.5 * (traces - 1.0), -1.0, 1.0)
        so3_rad = float(np.min(np.arccos(cos_angles)))
        so3_deg = float(np.degrees(so3_rad))
    elif n_sep == 1:
        symmetry_regime = "axisymmetric"
        # Geodesic distance on SO(3) / (SO(2) x Z_2) = RP^2 for the unique axis.
        so3_rad = float(per_axis_angle[well_separated_axes[0]])
        so3_deg = float(np.degrees(so3_rad))
    else:
        symmetry_regime = "isotropic"
        so3_rad = float("nan")
        so3_deg = float("nan")

    return CentralSPD3Error(
        log_euclidean_dist=log_euclidean_dist,
        scale_log_error=scale_log_error,
        scale_log_error_frob=scale_log_error_frob,
        scale_normalized_eig_log_ratios=scale_norm_ratios,
        shape_error=shape_error,
        eig_log_error=eig_log_error,
        so3_geodesic_error_rad=so3_rad,
        so3_geodesic_error_deg=so3_deg,
        per_axis_angle_rad=per_axis_angle,
        well_separated_axes=well_separated_axes,
        n_well_separated_axes=n_sep,
        gt_eig_ratios=(r21, r32),
        symmetry_regime=symmetry_regime,
        deviatoric_log_euclidean_dist=deviatoric_le_dist,
        specific_log_euclidean_dist=specific_le_dist,
        normalize_mode=normalize_mode,
        is_physical_hat=is_phys_hat,
        is_physical_gt=is_phys_gt,
    )


# ---------------------------------------------------------------------------
# (4) Center-of-Mass metrics
# ---------------------------------------------------------------------------


def compute_com_metrics(
    c_hat: ArrayLike,
    c_gt: ArrayLike,
    L: float,
    r_g: float,
    *,
    I_gt: ArrayLike | None = None,
    mass_gt: float | None = None,
) -> CoMMetrics:
    """Compute Euclidean (mm), %L, and gyration-normalized CoM error metrics.

    Parameters
    ----------
    c_hat : array-like of shape (3,)
        Estimated 3D center of mass in meters.
    c_gt : array-like of shape (3,)
        Ground-truth 3D center of mass in meters.
    L : float
        Characteristic object length (e.g., bounding-box diagonal) in meters.
    r_g : float
        Ground-truth 3D radius of gyration in meters.

    Returns
    -------
    CoMMetrics
        Contains ``euclidean_m``, ``euclidean_mm``, ``pct_L``, and
        ``gyration_normalized`` (``||c_hat - c_gt||_2 / r_g``).
    """
    ch = _as_vec3(c_hat, "c_hat")
    cg = _as_vec3(c_gt, "c_gt")
    if not np.isfinite(L) or L <= 0.0:
        raise ValueError(f"Characteristic length L must be positive and finite, got {L}.")
    if not np.isfinite(r_g) or r_g <= 0.0:
        raise ValueError(f"Radius of gyration r_g must be positive and finite, got {r_g}.")

    diff = ch - cg
    dist_m = float(np.linalg.norm(diff))
    mahal = float("nan")
    if I_gt is not None and mass_gt is not None:
        if not np.isfinite(mass_gt) or mass_gt <= 0.0:
            raise ValueError(f"mass_gt must be positive and finite, got {mass_gt}.")
        sym_gt, _, _ = _as_spd3(I_gt, "I_gt")
        # Spatial mass-distribution covariance Sigma_cov = (0.5*tr(I)*I_3 - I) / m
        sigma_cov = (0.5 * float(np.trace(sym_gt)) * np.eye(3, dtype=np.float64) - sym_gt) / float(
            mass_gt
        )
        cov_eigs, cov_vecs = np.linalg.eigh(0.5 * (sigma_cov + sigma_cov.T))
        if np.all(cov_eigs > _EPS_NORM):
            proj = cov_vecs.T @ diff
            mahal = float(np.sqrt(np.sum((proj * proj) / cov_eigs)))

    return CoMMetrics(
        euclidean_m=dist_m,
        euclidean_mm=dist_m * 1000.0,
        pct_L=100.0 * (dist_m / float(L)),
        gyration_normalized=dist_m / float(r_g),
        mahalanobis_principal=mahal,
    )


# ---------------------------------------------------------------------------
# (5) Sim(3) scale perturbation and scaling-law verification
# ---------------------------------------------------------------------------


def apply_sim3_scale_perturbation(
    V: float,
    m: float,
    c: ArrayLike,
    I: ArrayLike,
    s: float,
    rtol: float = 1e-12,
    atol: float = 1e-15,
) -> Sim3ScaleResult:
    """Apply a uniform Sim(3) scale factor ``s`` to mass properties and verify
    the exact continuum scaling laws:

    - Volume & mass: ``V' = s^3 V``, ``m' = s^3 m`` (``s^3`` law)
    - Center of mass: ``c' = s c`` (``s^1`` law)
    - Central inertia tensor: ``I' = s^5 I`` (``s^5`` law)
    - Squared radius of gyration & specific inertia:
      ``r_g'^2 = tr(I') / (2 m') = s^2 r_g^2`` and ``I' / m' = s^2 (I / m)``
      (``s^2`` law)

    Parameters
    ----------
    V : float
        Original volume (m^3, strictly positive).
    m : float
        Original mass (kg, strictly positive).
    c : array-like of shape (3,)
        Original 3D center of mass (m).
    I : array-like of shape (3, 3)
        Original central inertia tensor in SPD(3) (kg*m^2).
    s : float
        Uniform positive Sim(3) scale factor.
    rtol, atol : float
        Tolerances for verifying the scaling laws.

    Returns
    -------
    Sim3ScaleResult
        Scaled quantities, measured ratios, and boolean ``laws_verified``.
    """
    if not np.isfinite(V) or V <= 0.0:
        raise ValueError(f"Volume V must be positive and finite, got {V}.")
    if not np.isfinite(m) or m <= 0.0:
        raise ValueError(f"Mass m must be positive and finite, got {m}.")
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"Scale factor s must be positive and finite, got {s}.")

    c_vec = _as_vec3(c, "c")
    I_sym, _, _ = _as_spd3(I, "I")

    s2 = float(s * s)
    s3 = float(s2 * s)
    s5 = float(s3 * s2)

    V_scaled = float(s3 * V)
    m_scaled = float(s3 * m)
    c_scaled = float(s) * c_vec
    I_scaled = s5 * I_sym

    r_g_sq = float(np.trace(I_sym) / (2.0 * m))
    r_g_sq_scaled = float(np.trace(I_scaled) / (2.0 * m_scaled))

    specific_inertia = I_sym / float(m)
    specific_inertia_scaled = I_scaled / m_scaled

    s3_vol_ratio = V_scaled / float(V)
    s3_mass_ratio = m_scaled / float(m)
    s5_inertia_ratio = float(np.linalg.norm(I_scaled, ord="fro") / np.linalg.norm(I_sym, ord="fro"))
    s2_rg_sq_ratio = r_g_sq_scaled / r_g_sq
    s2_spec_ratio = float(
        np.linalg.norm(specific_inertia_scaled, ord="fro")
        / np.linalg.norm(specific_inertia, ord="fro")
    )

    laws_verified = bool(
        np.isclose(s3_vol_ratio, s3, rtol=rtol, atol=atol)
        and np.isclose(s3_mass_ratio, s3, rtol=rtol, atol=atol)
        and np.allclose(I_scaled, s5 * I_sym, rtol=rtol, atol=atol)
        and np.isclose(s5_inertia_ratio, s5, rtol=rtol, atol=atol)
        and np.isclose(s2_rg_sq_ratio, s2, rtol=rtol, atol=atol)
        and np.allclose(specific_inertia_scaled, s2 * specific_inertia, rtol=rtol, atol=atol)
    )

    return Sim3ScaleResult(
        scale=float(s),
        V_scaled=V_scaled,
        m_scaled=m_scaled,
        c_scaled=c_scaled,
        I_scaled=I_scaled,
        r_g_sq=r_g_sq,
        r_g_sq_scaled=r_g_sq_scaled,
        specific_inertia=specific_inertia,
        specific_inertia_scaled=specific_inertia_scaled,
        s3_volume_ratio=s3_vol_ratio,
        s3_mass_ratio=s3_mass_ratio,
        s5_inertia_ratio=s5_inertia_ratio,
        s2_rg_sq_ratio=s2_rg_sq_ratio,
        s2_specific_inertia_ratio=s2_spec_ratio,
        laws_verified=laws_verified,
    )


# ---------------------------------------------------------------------------
# (6) Robotics proxies: static tipping margin & antipodal grasp torque
# ---------------------------------------------------------------------------


def _extract_xy(point: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(point, dtype=np.float64)
    if arr.shape == (3,):
        xy = arr[:2]
    elif arr.shape == (2,):
        xy = arr
    else:
        raise ValueError(f"{name} must have shape (2,) or (3,), got {arr.shape}.")
    if not np.all(np.isfinite(xy)):
        raise ValueError(f"{name} contains non-finite values.")
    return xy


def _signed_distance_to_convex_polygon(
    point_xy: NDArray[np.float64],
    ccw_vertices: NDArray[np.float64],
) -> float:
    """Exact signed Euclidean distance from a 2D point to a CCW convex polygon.

    Positive inside, zero on boundary, negative outside (using exact point-to-
    segment distance outside so corner regions are exact).
    """
    v0 = ccw_vertices
    v1 = np.roll(ccw_vertices, -1, axis=0)
    edges = v1 - v0
    edge_len_sq = np.einsum("ij,ij->i", edges, edges)
    edge_len = np.sqrt(edge_len_sq)

    # Inward unit normals for CCW polygon: (-ey, ex) / ||e||.
    inward_normals = np.column_stack((-edges[:, 1], edges[:, 0])) / edge_len[:, None]
    rel = point_xy[None, :] - v0
    signed_halfspace = np.einsum("ij,ij->i", rel, inward_normals)
    min_halfspace = float(np.min(signed_halfspace))

    if min_halfspace >= 0.0:
        return min_halfspace

    # Outside: compute exact minimum Euclidean distance to all boundary segments.
    t = np.clip(np.einsum("ij,ij->i", rel, edges) / edge_len_sq, 0.0, 1.0)
    closest = v0 + t[:, None] * edges
    dists = np.linalg.norm(point_xy[None, :] - closest, axis=1)
    return -float(np.min(dists))


def _project_point_gravity_frame(
    point: ArrayLike,
    name: str,
    up_unit: NDArray[np.float64],
    support_plane_z: float,
) -> tuple[NDArray[np.float64], float]:
    """Project 2D or 3D CoM onto the support plane orthogonal to gravity and return (xy, height).

    For standard vertical gravity (``up_unit == [0, 0, 1]``), world ``(x, y)``
    coordinates are preserved directly. When a non-vertical ``gravity`` vector is
    supplied, 3D points (such as ``c_hat`` and ``c_gt``) are projected into the
    auto-generated right-handed orthonormal ``(e1, e2)`` plane orthogonal to
    ``gravity`` (``e1 = normalize(ref x up_unit)``, ``e2 = up_unit x e1`` with
    ``ref = [1, 0, 0]`` or ``[0, 1, 0]`` when ``|up_unit . ref| > 0.9``). Callers
    must supply ``support_polygon_2d`` in that same ``(e1, e2)`` basis.
    """
    arr = np.asarray(point, dtype=np.float64)
    if arr.shape == (2,):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values.")
        return arr, float("nan")
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (2,) or (3,), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")

    # Standard vertical gravity (-z): preserve exact world (x, y) coordinates.
    if np.allclose(up_unit, np.array([0.0, 0.0, 1.0]), atol=1e-9):
        return arr[:2], float(arr[2] - support_plane_z)

    # Arbitrary gravity orientation: deterministic right-handed basis (e1, e2, up_unit).
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(up_unit, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(ref, up_unit)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(up_unit, e1)
    xy = np.array([float(np.dot(arr, e1)), float(np.dot(arr, e2))], dtype=np.float64)
    height = float(np.dot(arr, up_unit)) - float(support_plane_z)
    return xy, height


def compute_static_tipping_margin_error(
    c_hat: ArrayLike,
    c_gt: ArrayLike,
    support_polygon_2d: ArrayLike,
    *,
    support_plane_z: float = 0.0,
    gravity: ArrayLike | None = None,
) -> StaticTippingMarginResult:
    """Compute static tipping margin and height-aware critical tilt-angle error.

    The physical support polygon is taken as the 2D convex hull of
    ``support_polygon_2d`` (contact vertices in the support plane orthogonal to
    gravity). A positive margin indicates the projected CoM lies inside the
    support polygon (statically stable); a negative margin indicates it lies
    outside (tipping).

    When 3D CoMs are provided with positive elevation ``h = c_z - support_plane_z > 0``,
    also computes the physically governing critical tilt angle
    ``theta_tip = degrees(atan2(margin, h))`` and critical horizontal disturbance
    acceleration ``a_tip = ||g|| * margin / h``.

    Parameters
    ----------
    c_hat : array-like of shape (3,) or (2,)
        Estimated CoM in meters.
    c_gt : array-like of shape (3,) or (2,)
        Ground-truth CoM in meters.
    support_polygon_2d : array-like of shape (K>=3, 2)
        2D support contact points or polygon vertices in meters. For standard
        vertical gravity (``[0, 0, -g]``), coordinates are in world ``(x, y)``.
        When a non-vertical ``gravity`` vector is supplied, ``c_hat`` and
        ``c_gt`` are projected into the auto-generated orthonormal ``(e1, e2)``
        plane orthogonal to ``gravity`` (see ``_project_point_gravity_frame``),
        so callers must supply ``support_polygon_2d`` in that same ``(e1, e2)``
        basis.
    support_plane_z : float, default=0.0
        Elevation of the support plane along ``-g / ||g||`` in meters.
    gravity : array-like of shape (3,), optional
        Gravity acceleration vector in m/s^2. Defaults to ``[0.0, 0.0, -9.80665]``.
        When non-vertical, ``c_hat`` and ``c_gt`` are projected onto the
        auto-generated right-handed orthonormal basis ``(e1, e2)`` orthogonal to
        ``gravity``, and ``support_polygon_2d`` must be expressed in that same
        ``(e1, e2)`` basis.
    """
    if not np.isfinite(support_plane_z):
        raise ValueError(f"support_plane_z must be finite, got {support_plane_z}.")

    if gravity is None:
        g_vec = np.array([0.0, 0.0, -STANDARD_GRAVITY_MPS2], dtype=np.float64)
    else:
        g_vec = _as_vec3(gravity, "gravity")
    g_norm = float(np.linalg.norm(g_vec))
    if g_norm <= _EPS_NORM:
        raise ValueError("gravity vector must have strictly positive norm.")
    up_unit = -g_vec / g_norm

    p_hat, h_hat = _project_point_gravity_frame(c_hat, "c_hat", up_unit, float(support_plane_z))
    p_gt, h_gt = _project_point_gravity_frame(c_gt, "c_gt", up_unit, float(support_plane_z))

    poly = np.asarray(support_polygon_2d, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3:
        raise ValueError(
            f"support_polygon_2d must have shape (K>=3, 2), got {poly.shape}."
        )
    if not np.all(np.isfinite(poly)):
        raise ValueError("support_polygon_2d contains non-finite values.")

    hull = ConvexHull(poly)
    ccw_verts = poly[hull.vertices]  # scipy ConvexHull vertices are CCW in 2D.

    margin_hat = _signed_distance_to_convex_polygon(p_hat, ccw_verts)
    margin_gt = _signed_distance_to_convex_polygon(p_gt, ccw_verts)
    margin_err = margin_hat - margin_gt
    abs_err = abs(margin_err)

    stable_hat = bool(margin_hat >= 0.0)
    stable_gt = bool(margin_gt >= 0.0)

    tilt_hat_deg = (
        float(np.degrees(np.arctan2(margin_hat, h_hat)))
        if np.isfinite(h_hat) and h_hat > 1e-12
        else float("nan")
    )
    tilt_gt_deg = (
        float(np.degrees(np.arctan2(margin_gt, h_gt)))
        if np.isfinite(h_gt) and h_gt > 1e-12
        else float("nan")
    )
    tilt_err_deg = (
        float(tilt_hat_deg - tilt_gt_deg)
        if np.isfinite(tilt_hat_deg) and np.isfinite(tilt_gt_deg)
        else float("nan")
    )
    abs_tilt_err_deg = abs(tilt_err_deg) if np.isfinite(tilt_err_deg) else float("nan")
    accel_hat = (
        float(g_norm * (margin_hat / h_hat))
        if np.isfinite(h_hat) and h_hat > 1e-12
        else float("nan")
    )
    accel_gt = (
        float(g_norm * (margin_gt / h_gt))
        if np.isfinite(h_gt) and h_gt > 1e-12
        else float("nan")
    )

    return StaticTippingMarginResult(
        margin_hat=margin_hat,
        margin_gt=margin_gt,
        margin_error=margin_err,
        abs_margin_error=abs_err,
        abs_margin_error_mm=abs_err * 1000.0,
        stable_hat=stable_hat,
        stable_gt=stable_gt,
        stability_mismatch=bool(stable_hat != stable_gt),
        height_hat_m=h_hat,
        height_gt_m=h_gt,
        critical_tilt_hat_deg=tilt_hat_deg,
        critical_tilt_gt_deg=tilt_gt_deg,
        critical_tilt_error_deg=tilt_err_deg,
        abs_critical_tilt_error_deg=abs_tilt_err_deg,
        critical_accel_hat_mps2=accel_hat,
        critical_accel_gt_mps2=accel_gt,
    )


def compute_antipodal_grasp_torque_error(
    c_hat: ArrayLike,
    c_gt: ArrayLike,
    mass_gt: float,
    grasp_midpoint: ArrayLike,
    gravity: ArrayLike | None = None,
    *,
    mass_hat: float | None = None,
    char_length: float | None = None,
) -> AntipodalGraspTorqueResult:
    """Compute quasi-static antipodal grasp gravitational torque error about a grasp midpoint.

    Supports both:
    - **CoM-isolated mode** (``mass_hat=None``): uses oracle ``mass_gt`` for both
      ``tau_hat`` and ``tau_gt``, isolating horizontal CoM localization error
      ``(c_hat - c_gt) x (mass_gt * g)``.
    - **Coupled mass + CoM mode** (``mass_hat`` provided): evaluates
      ``tau_hat = (c_hat - p_grasp) x (mass_hat * g)`` against
      ``tau_gt = (c_gt - p_grasp) x (mass_gt * g)``, preserving grasp-midpoint
      ``p_grasp`` lever-arm sensitivity and mass-CoM coupling.

    When ``char_length`` (L > 0, meters) is provided, computes bounded
    ``normalized_torque_error = ||tau_hat - tau_gt||_2 / (mass_gt * ||g|| * L)``,
    avoiding divergence of ``relative_torque_error`` near zero-torque grasps
    where ``p_grasp`` aligns vertically with ``c_gt``.
    """
    ch = _as_vec3(c_hat, "c_hat")
    cg = _as_vec3(c_gt, "c_gt")
    pg = _as_vec3(grasp_midpoint, "grasp_midpoint")
    if not np.isfinite(mass_gt) or mass_gt <= 0.0:
        raise ValueError(f"mass_gt must be positive and finite, got {mass_gt}.")
    if mass_hat is not None and (not np.isfinite(mass_hat) or mass_hat <= 0.0):
        raise ValueError(f"mass_hat must be positive and finite, got {mass_hat}.")
    if char_length is not None and (not np.isfinite(char_length) or char_length <= 0.0):
        raise ValueError(f"char_length must be positive and finite, got {char_length}.")

    if gravity is None:
        g_vec = np.array([0.0, 0.0, -STANDARD_GRAVITY_MPS2], dtype=np.float64)
    else:
        g_vec = _as_vec3(gravity, "gravity")

    m_gt = float(mass_gt)
    m_hat = m_gt if mass_hat is None else float(mass_hat)
    mass_mode = "oracle_mass_com_isolated" if mass_hat is None else "coupled_mass_and_com"

    weight_gt = m_gt * g_vec
    weight_hat = m_hat * g_vec
    tau_hat = np.cross(ch - pg, weight_hat)
    tau_gt = np.cross(cg - pg, weight_gt)
    tau_err_vec = tau_hat - tau_gt

    tau_hat_norm = float(np.linalg.norm(tau_hat))
    tau_gt_norm = float(np.linalg.norm(tau_gt))
    tau_err_norm = float(np.linalg.norm(tau_err_vec))
    tau_mag_err = abs(tau_hat_norm - tau_gt_norm)
    rel_err = tau_err_norm / tau_gt_norm if tau_gt_norm > _EPS_NORM else float("nan")
    com_iso_err_norm = float(np.linalg.norm(np.cross(ch - cg, weight_gt)))

    g_norm = float(np.linalg.norm(g_vec))
    if char_length is not None and g_norm > _EPS_NORM:
        norm_err = tau_err_norm / (m_gt * g_norm * float(char_length))
    else:
        norm_err = float("nan")

    return AntipodalGraspTorqueResult(
        torque_hat=tau_hat,
        torque_gt=tau_gt,
        torque_hat_norm=tau_hat_norm,
        torque_gt_norm=tau_gt_norm,
        torque_error_vec=tau_err_vec,
        torque_error_norm=tau_err_norm,
        torque_mag_error=tau_mag_err,
        relative_torque_error=rel_err,
        mass_mode=mass_mode,
        mass_hat=m_hat,
        mass_gt=m_gt,
        normalized_torque_error=norm_err,
        com_isolated_torque_error_norm=com_iso_err_norm,
    )


__all__ = [
    "STANDARD_GRAVITY_MPS2",
    "MassProperties",
    "CentralSPD3Error",
    "CoMMetrics",
    "Sim3ScaleResult",
    "StaticTippingMarginResult",
    "AntipodalGraspTorqueResult",
    "is_physically_realizable_inertia",
    "compute_specific_inertia",
    "compute_polyhedral_inertia",
    "compute_voxel_heterogeneous_inertia",
    "compute_blended_voxel_inertia",
    "decompose_central_spd3_error",
    "compute_com_metrics",
    "apply_sim3_scale_perturbation",
    "compute_static_tipping_margin_error",
    "compute_antipodal_grasp_torque_error",
]
