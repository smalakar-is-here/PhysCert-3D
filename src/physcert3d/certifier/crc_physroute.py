"""CRC-PhysRoute: Conformal Geometric-Topological Certification and Selective Physics Routing.

Implements the Stage 2 & Stage 3 certification and routing framework for PhysCert-3D:
  1. Six-feature geometric non-conformity vector:
       z(M) = [1 - IoU, 1 - SoliditySim, AR_Err, 1 - EdgeF1, FSVR, sigma_mv]^T
  2. Monotone non-negative ridge regression (L2-regularized NNLS via scipy.optimize.nnls)
     fitted strictly on train objects to produce S_geom(M) = w^T z(M) with w >= 0.
  3. Split-Conformal Risk Control (CRC; Theorem 2) calibration computing exact tie-safe
     lambda_hat_alpha = sup { lambda : (sum L_g(lambda) + B) / (n_obj + 1) <= alpha }
     under left-continuous strict acceptance A(lambda) = {M : T(M) = 1, S_geom(M) < lambda}
     with finite-sample guarantee E[L_{n+1}(lambda_hat_alpha)] <= alpha,
     plus zero-leakage object-level nested 5-fold cross-validation and Risk-Coverage (AURC).
  4. Test-time uncertainty-gated selective physics router deciding between
     REJECT/REPAIR, MODE_A (homogeneous), and MODE_B1 (VLM semantic density),
     together with positive-part uncertainty-gated shrinkage (with Bonferroni beta/2
     union-bound split for joint (1 - beta) routing confidence) and bottleneck attribution
     argmax_j (w_j * z_j).

Pure NumPy / SciPy / scikit-learn implementation with zero external ML framework dependencies.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import nnls
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

FEATURE_NAMES: tuple[str, ...] = (
    "1-IoU",
    "1-SoliditySim",
    "AR_Err",
    "1-EdgeF1",
    "FSVR",
    "sigma_mv",
)
NUM_FEATURES: int = len(FEATURE_NAMES)


class RouteDecision(str, Enum):
    """Test-time selective physics routing outcomes."""

    REJECT_REPAIR = "REJECT/REPAIR"
    MODE_A = "MODE_A"
    MODE_B1 = "MODE_B1"


@dataclass(frozen=True)
class CalibrationResult:
    """Outputs of Split-Conformal Risk Control calibration (Theorem 2)."""

    alpha: float
    lambda_hat: float
    n_cal: int
    n_topo_valid: int
    empirical_risk: float
    crc_upper_bound: float
    coverage: float
    feasible: bool
    loss_bound: float = 1.0
    n_cal_rows: int | None = None
    clustered: bool = False


@dataclass(frozen=True)
class RiskCoverageResult:
    """Risk-Coverage curve and Area Under the Risk-Coverage curve (AURC) metrics."""

    coverages: NDArray[np.float64]
    selective_risks: NDArray[np.float64]
    unconditional_risks: NDArray[np.float64]
    thresholds: NDArray[np.float64]
    aurc: float
    oracle_aurc: float
    e_aurc: float
    max_coverage: float


@dataclass(frozen=True)
class RouteInferenceResult:
    """Structured output of Stage 3 test-time certification and selective routing."""

    decision: RouteDecision
    certified: bool
    score: float
    lambda_hat: float
    topo_ok: bool
    bottleneck_index: int
    bottleneck_feature: str
    feature_contributions: dict[str, float]
    rejection_reason: str | None
    delta_b1: float
    u_geom: float
    q_vlm: float
    sigma_vlm: float
    routing_margin: float
    shrinkage_gamma: float
    c_selected: NDArray[np.float64] | None
    c_shrunk: NDArray[np.float64] | None


@dataclass(frozen=True)
class FoldCVResult:
    """Per-fold evaluation summary for object-level nested cross-validation."""

    fold: int
    n_train_objects: int
    n_cal_objects: int
    n_test_objects: int
    n_test_samples: int
    selected_ridge_alpha: float
    lambda_hat: float
    empirical_risk: float
    coverage: float
    auroc: float | None
    aurc: float
    oracle_aurc: float
    e_aurc: float


@dataclass(frozen=True)
class NestedCVResult:
    """Aggregated out-of-fold results from zero-leakage object-level nested CV."""

    alpha: float
    n_outer_folds: int
    fold_results: tuple[FoldCVResult, ...]
    oof_scores: NDArray[np.float64]
    oof_accepted: NDArray[np.bool_]
    oof_lambda_hats: NDArray[np.float64]
    overall_empirical_risk: float
    overall_coverage: float
    overall_auroc: float | None
    risk_coverage: RiskCoverageResult
    mean_fold_auroc: float | None = None
    sd_fold_auroc: float | None = None
    clustered_calibration: bool = False


def _trapezoid(y: NDArray[np.float64], x: NDArray[np.float64]) -> float:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    trapz_fn = getattr(np, "trapezoid", None)
    if trapz_fn is not None:
        return float(trapz_fn(y, x))
    return float(np.trapz(y, x))  # pragma: no cover


def _compute_inverse_cluster_weights(
    object_ids: NDArray[Any],
) -> tuple[NDArray[np.float64], int, bool]:
    """Return inverse-multiplicity row weights summing to n_unique_objects.

    Each unique object g with m_g rows receives per-row weight 1 / m_g so that
    object-level averages equal sum_i (w_i * x_i) / n_unique_objects.
    """
    _, inv_idx, counts = np.unique(object_ids, return_inverse=True, return_counts=True)
    n_objs = int(counts.size)
    row_weights = (1.0 / counts[inv_idx]).astype(np.float64)
    clustered = bool(n_objs < object_ids.size)
    return row_weights, n_objs, clustered


def _validate_feature_array(
    z: ArrayLike,
    *,
    expect_1d: bool = False,
    allow_negative: bool = False,
) -> NDArray[np.float64]:
    """Validate shape, finiteness, and non-negativity of 6-feature non-conformity inputs."""
    arr = np.asarray(z, dtype=np.float64)
    if expect_1d:
        if arr.ndim != 1 or arr.shape[0] != NUM_FEATURES:
            raise ValueError(
                f"Expected 1D feature vector of length {NUM_FEATURES} "
                f"{FEATURE_NAMES}, got shape {arr.shape}."
            )
    else:
        if arr.ndim == 1:
            if arr.shape[0] != NUM_FEATURES:
                raise ValueError(
                    f"Expected feature vector of length {NUM_FEATURES}, got {arr.shape[0]}."
                )
            arr = arr.reshape(1, NUM_FEATURES)
        elif arr.ndim != 2 or arr.shape[1] != NUM_FEATURES:
            raise ValueError(
                f"Expected 2D feature matrix of shape (n_samples, {NUM_FEATURES}), "
                f"got shape {arr.shape}."
            )

    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature array contains NaN or infinite values.")
    if not allow_negative and np.any(arr < -1e-12):
        raise ValueError(
            "Non-conformity features must be non-negative; "
            f"minimum observed value was {float(np.min(arr)):.6g}."
        )
    if not allow_negative:
        arr = np.maximum(arr, 0.0)
    return arr


def build_nonconformity_vector(
    iou: float,
    solidity_sim: float,
    ar_err: float,
    edge_f1: float,
    fsvr: float,
    sigma_mv: float,
    *,
    clip_unit_metrics: bool = True,
) -> NDArray[np.float64]:
    """Construct the 6-feature geometric non-conformity vector z(M).

    z(M) = [1 - IoU, 1 - SoliditySim, AR_Err, 1 - EdgeF1, FSVR, sigma_mv]^T.

    Parameters
    ----------
    iou : float
        Held-out silhouette Intersection-over-Union in [0, 1].
    solidity_sim : float
        Held-out 2D silhouette solidity similarity in [0, 1].
    ar_err : float
        Aspect-ratio error >= 0.
    edge_f1 : float
        Silhouette boundary Edge-F1 score in [0, 1].
    fsvr : float
        Free-Space Violation Rate in [0, 1] (fraction of closed triangles
        intersecting observed empty train rays).
    sigma_mv : float
        Cross-view depth/normal reprojection variance >= 0.
    clip_unit_metrics : bool, default=True
        If True, clips unit-interval metrics into [0, 1] and non-negative metrics at 0.

    Returns
    -------
    np.ndarray
        Float64 array of shape (6,).
    """
    vals = np.array(
        [iou, solidity_sim, ar_err, edge_f1, fsvr, sigma_mv],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(vals)):
        raise ValueError("All raw geometric metrics must be finite.")

    if clip_unit_metrics:
        z_iou = float(np.clip(1.0 - iou, 0.0, 1.0))
        z_sol = float(np.clip(1.0 - solidity_sim, 0.0, 1.0))
        z_ar = float(max(0.0, ar_err))
        z_edge = float(np.clip(1.0 - edge_f1, 0.0, 1.0))
        z_fsvr = float(np.clip(fsvr, 0.0, 1.0))
        z_mv = float(max(0.0, sigma_mv))
    else:
        z_iou = float(1.0 - iou)
        z_sol = float(1.0 - solidity_sim)
        z_ar = float(ar_err)
        z_edge = float(1.0 - edge_f1)
        z_fsvr = float(fsvr)
        z_mv = float(sigma_mv)

    return _validate_feature_array(
        np.array([z_iou, z_sol, z_ar, z_edge, z_fsvr, z_mv], dtype=np.float64),
        expect_1d=True,
    )


def build_nonconformity_matrix(
    records: Sequence[Mapping[str, float]],
    *,
    clip_unit_metrics: bool = True,
) -> NDArray[np.float64]:
    """Build an (n_samples, 6) non-conformity matrix from metric dictionaries.

    Each record must provide keys:
        'iou', 'solidity_sim', 'ar_err', 'edge_f1', 'fsvr', 'sigma_mv'.
    """
    if len(records) == 0:
        return np.empty((0, NUM_FEATURES), dtype=np.float64)

    rows = [
        build_nonconformity_vector(
            iou=float(r["iou"]),
            solidity_sim=float(r["solidity_sim"]),
            ar_err=float(r["ar_err"]),
            edge_f1=float(r["edge_f1"]),
            fsvr=float(r["fsvr"]),
            sigma_mv=float(r["sigma_mv"]),
            clip_unit_metrics=clip_unit_metrics,
        )
        for r in records
    ]
    return np.vstack(rows)


def log_euclidean_spd_distance(
    i_hat: ArrayLike,
    i_true: ArrayLike,
    *,
    eps: float = 0.0,
) -> float:
    """Compute the exact Log-Euclidean distance d_LE(I_hat, I_true) on SPD(3).

    d_LE(A, B) = ||log(A) - log(B)||_F for symmetric positive-definite matrices A, B.

    Parameters
    ----------
    i_hat : array-like of shape (3, 3)
        Estimated central inertia tensor in SPD(3).
    i_true : array-like of shape (3, 3)
        Ground-truth central inertia tensor in SPD(3).
    eps : float, default=0.0
        Optional eigenvalue floor. Defaults to 0.0 (exact ``np.log(eigvals)``
        matching ``inertia_and_robotics.decompose_central_spd3_error`` after
        verifying strict positive definiteness).
    """
    a = np.asarray(i_hat, dtype=np.float64)
    b = np.asarray(i_true, dtype=np.float64)
    if a.shape != (3, 3) or b.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) inertia tensors, got {a.shape} and {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Inertia tensors must be finite.")
    if eps < 0.0 or not np.isfinite(eps):
        raise ValueError(f"eps must be finite and >= 0, got {eps}.")

    if not np.allclose(a, a.T, atol=1e-6):
        raise ValueError("i_hat is not symmetric.")
    if not np.allclose(b, b.T, atol=1e-6):
        raise ValueError("i_true is not symmetric.")

    a_sym = 0.5 * (a + a.T)
    b_sym = 0.5 * (b + b.T)

    eigvals_a, eigvecs_a = np.linalg.eigh(a_sym)
    eigvals_b, eigvecs_b = np.linalg.eigh(b_sym)

    if np.any(eigvals_a <= 0.0) or np.any(eigvals_b <= 0.0):
        raise ValueError("Inertia tensors must be strictly positive definite (SPD(3)).")

    lam_a = np.maximum(eigvals_a, eps) if eps > 0.0 else eigvals_a
    lam_b = np.maximum(eigvals_b, eps) if eps > 0.0 else eigvals_b
    log_a = (eigvecs_a * np.log(lam_a)) @ eigvecs_a.T
    log_b = (eigvecs_b * np.log(lam_b)) @ eigvecs_b.T
    return float(np.linalg.norm(log_a - log_b, ord="fro"))


def compute_inertial_loss(
    com_err_norm: ArrayLike,
    inertia_le_dist: ArrayLike,
    *,
    eps_c: float = 0.05,
    eps_i: float = 0.25,
    topo_ok: ArrayLike | None = None,
    loss_bound: float = 1.0,
) -> NDArray[np.float64] | float:
    """Compute bounded composite inertial risk loss l(M) in [0, B] (Theorem 2).

    For topologically valid meshes (T(M) = 1 with I_cent_hat in SPD(3)):
        l(M) = min(B, B * max(||c_hat - c*|| / (eps_c * L), d_LE(I_cent_hat, I_cent*) / eps_i))
    with B = ``loss_bound`` (default 1.0).

    Explicit domain convention for T(M) = 0 (Theorem 2 / Remark): whenever
    ``topo_ok`` is provided and ``T(M_i) == 0`` (or inertial errors are non-finite
    because I_cent_hat is not in SPD(3) on an open/non-manifold mesh), l(M_i) is
    explicitly assigned ``loss_bound`` (B = 1.0) so l(M_i) in [0, B] is always
    well-defined while L_i(lambda) = l(M_i) * 1{M_i in A(lambda)} = 0 for all lambda.
    """
    if eps_c <= 0.0 or eps_i <= 0.0:
        raise ValueError("Tolerances eps_c and eps_i must be strictly positive.")
    if not np.isfinite(loss_bound) or loss_bound <= 0.0:
        raise ValueError(f"loss_bound must be finite and > 0, got {loss_bound}.")

    is_scalar = (
        np.ndim(com_err_norm) == 0
        and np.ndim(inertia_le_dist) == 0
        and (topo_ok is None or np.ndim(topo_ok) == 0)
    )
    c_arr, i_arr = np.broadcast_arrays(
        np.asarray(com_err_norm, dtype=np.float64),
        np.asarray(inertia_le_dist, dtype=np.float64),
    )

    if topo_ok is None:
        if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(i_arr))):
            raise ValueError("Inertial errors must be finite when topo_ok is not provided.")
        loss = np.clip(loss_bound * np.maximum(c_arr / eps_c, i_arr / eps_i), 0.0, loss_bound)
        return float(loss) if is_scalar else np.asarray(loss, dtype=np.float64)

    t_arr = np.broadcast_to(np.asarray(topo_ok, dtype=bool), c_arr.shape)
    finite_mask = np.isfinite(c_arr) & np.isfinite(i_arr)
    if np.any(t_arr & (~finite_mask)):
        raise ValueError(
            "Topologically valid samples (topo_ok=True) must have finite inertial errors."
        )

    safe_c = np.where(t_arr & finite_mask, c_arr, 0.0)
    safe_i = np.where(t_arr & finite_mask, i_arr, 0.0)
    raw_loss = np.clip(loss_bound * np.maximum(safe_c / eps_c, safe_i / eps_i), 0.0, loss_bound)
    loss = np.where(t_arr, raw_loss, float(loss_bound))
    return float(loss) if is_scalar else np.asarray(loss, dtype=np.float64)


def fit_monotone_ridge_nnls(
    z_train: ArrayLike,
    y_train: ArrayLike,
    *,
    ridge_alpha: float = 1e-2,
    normalize_features: bool = True,
    sample_weight: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit monotone non-negative ridge weights via L2-regularized NNLS.

    Solves:
        min_{w >= 0} (1 / W) * sum_i omega_i * (z_i^T w - y_i)^2 + ridge_alpha * ||w||_2^2
    using exact data augmentation and scipy.optimize.nnls.

    When `normalize_features=True`, each feature column is scaled by its train-only
    positive RMS scale (no mean-centering, preserving z >= 0 and monotonicity), and
    the inverse scale is folded back into the returned effective weights so that
    S_geom(z) = z @ weights holds verbatim in raw feature coordinates.

    Returns
    -------
    weights : np.ndarray of shape (6,)
        Non-negative effective weights in raw feature space.
    feature_scales : np.ndarray of shape (6,)
        Positive train-only feature scales used during ridge regularization.
    """
    if ridge_alpha < 0.0 or not np.isfinite(ridge_alpha):
        raise ValueError(f"ridge_alpha must be finite and >= 0, got {ridge_alpha}.")

    z = _validate_feature_array(z_train, expect_1d=False)
    y = np.asarray(y_train, dtype=np.float64).ravel()
    n_samples, n_features = z.shape

    if y.shape[0] != n_samples:
        raise ValueError(
            f"Length mismatch: z_train has {n_samples} rows, y_train has {y.shape[0]}."
        )
    if n_samples == 0:
        raise ValueError("Cannot fit weights on an empty training set.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y_train contains NaN or infinite values.")

    if sample_weight is None:
        sw = np.ones(n_samples, dtype=np.float64)
    else:
        sw = np.asarray(sample_weight, dtype=np.float64).ravel()
        if sw.shape[0] != n_samples:
            raise ValueError("sample_weight length must match z_train rows.")
        if np.any(sw < 0.0) or not np.all(np.isfinite(sw)) or np.sum(sw) <= 0.0:
            raise ValueError("sample_weight must be finite, non-negative, with positive sum.")

    # Normalize weights so objective matches weighted mean squared error + ridge_alpha * ||w||^2
    sw_norm = sw / np.sum(sw)
    sqrt_sw = np.sqrt(sw_norm)

    if normalize_features:
        rms = np.sqrt(np.sum(sw_norm[:, None] * (z ** 2), axis=0))
        feature_scales = np.where(rms > 1e-8, rms, 1.0)
    else:
        feature_scales = np.ones(n_features, dtype=np.float64)

    z_scaled = z / feature_scales[None, :]
    design = z_scaled * sqrt_sw[:, None]
    target = y * sqrt_sw

    if ridge_alpha > 0.0:
        reg_block = np.sqrt(ridge_alpha) * np.eye(n_features, dtype=np.float64)
        design_aug = np.vstack([design, reg_block])
        target_aug = np.concatenate([target, np.zeros(n_features, dtype=np.float64)])
    else:
        design_aug = design
        target_aug = target

    w_scaled, _ = nnls(design_aug, target_aug)
    weights = w_scaled / feature_scales

    if np.all(weights <= 1e-15):
        warnings.warn(
            "All fitted NNLS weights are zero (degenerate target or zero-signal features); "
            "falling back to scale-normalized uniform non-negative weights.",
            RuntimeWarning,
            stacklevel=2,
        )
        weights = (1.0 / (n_features * feature_scales)).astype(np.float64)

    return weights.astype(np.float64), feature_scales.astype(np.float64)


def compute_risk_coverage_curve(
    scores: ArrayLike,
    losses: ArrayLike,
    topo_ok: ArrayLike | None = None,
    *,
    loss_bound: float = 1.0,
) -> RiskCoverageResult:
    """Compute Risk-Coverage curve, AURC, Oracle AURC, and Excess-AURC (E-AURC).

    Objects with `topo_ok == False` are never accepted regardless of score, matching
    the nested acceptance family A(lambda) = {M : T(M) = 1, S_geom(M) < lambda}.
    Tied scores are grouped atomically so risk changes strictly at unique score jumps.
    """
    if not np.isfinite(loss_bound) or loss_bound <= 0.0:
        raise ValueError(f"loss_bound must be finite and > 0, got {loss_bound}.")

    s = np.asarray(scores, dtype=np.float64).ravel()
    l = np.asarray(losses, dtype=np.float64).ravel()
    n = s.shape[0]
    if n == 0 or l.shape[0] != n:
        raise ValueError("scores and losses must be non-empty 1D arrays of equal length.")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must be finite.")

    if topo_ok is None:
        valid = np.ones(n, dtype=bool)
    else:
        valid = np.asarray(topo_ok, dtype=bool).ravel()
        if valid.shape[0] != n:
            raise ValueError("topo_ok length must match scores.")

    # Explicit bounded loss domain l in [0, B] even when T == 0
    if np.any(valid & (~np.isfinite(l))):
        raise ValueError("losses must be finite on all topologically valid samples.")
    l = np.where(valid, l, np.where(np.isfinite(l), l, float(loss_bound)))

    if np.any(l < -1e-12) or np.any(l > loss_bound + 1e-12):
        raise ValueError(f"losses must lie in [0, {loss_bound}].")
    l = np.clip(l, 0.0, loss_bound)

    n_valid = int(np.sum(valid))
    if n_valid == 0:
        zeros = np.array([0.0], dtype=np.float64)
        return RiskCoverageResult(
            coverages=zeros,
            selective_risks=zeros,
            unconditional_risks=zeros,
            thresholds=np.array([-np.inf], dtype=np.float64),
            aurc=0.0,
            oracle_aurc=0.0,
            e_aurc=0.0,
            max_coverage=0.0,
        )

    s_valid = s[valid]
    l_valid = l[valid]

    order = np.argsort(s_valid, kind="mergesort")
    s_sorted = s_valid[order]
    l_sorted = l_valid[order]

    # Group tied scores atomically
    unique_scores, group_starts, group_counts = np.unique(
        s_sorted, return_index=True, return_counts=True
    )
    cum_loss_all = np.cumsum(l_sorted)
    group_ends = group_starts + group_counts - 1
    cum_loss_grouped = cum_loss_all[group_ends]
    cum_accepted = group_ends + 1

    coverages = cum_accepted.astype(np.float64) / float(n)
    selective_risks = cum_loss_grouped / cum_accepted.astype(np.float64)
    unconditional_risks = cum_loss_grouped / float(n)

    # Prepend origin point for clean trapezoidal integration from coverage 0
    cov_curve = np.concatenate([[0.0], coverages])
    sel_curve = np.concatenate([[selective_risks[0]], selective_risks])
    unc_curve = np.concatenate([[0.0], unconditional_risks])
    thr_curve = np.concatenate([[-np.inf], unique_scores])
    aurc = _trapezoid(sel_curve, cov_curve)

    # Oracle AURC over the same topologically valid pool (sorting by true loss ascending)
    l_oracle_sorted = np.sort(l_valid)
    oracle_cum_loss = np.cumsum(l_oracle_sorted)
    oracle_counts = np.arange(1, n_valid + 1, dtype=np.float64)
    oracle_cov = np.concatenate([[0.0], oracle_counts / float(n)])
    oracle_sel = np.concatenate(
        [[oracle_cum_loss[0]], oracle_cum_loss / oracle_counts]
    )
    oracle_aurc = _trapezoid(oracle_sel, oracle_cov)

    return RiskCoverageResult(
        coverages=cov_curve,
        selective_risks=sel_curve,
        unconditional_risks=unc_curve,
        thresholds=thr_curve,
        aurc=aurc,
        oracle_aurc=oracle_aurc,
        e_aurc=aurc - oracle_aurc,
        max_coverage=float(coverages[-1]),
    )


def _split_conformal_quantile(values: NDArray[np.float64], beta: float) -> float:
    """Finite-sample (1 - beta) split-conformal quantile over calibration residuals."""
    if not (0.0 < beta < 1.0):
        raise ValueError(f"beta must be in (0, 1), got {beta}.")
    n = values.shape[0]
    if n == 0:
        return float("inf")
    level = min(1.0, np.ceil((n + 1) * (1.0 - beta)) / float(n))
    return float(np.quantile(values, level, method="higher"))


class CRCPhysRouteCertifier:
    """Split-Conformal Risk-Controlled Geometric Certifier & Selective Physics Router.

    Attributes
    ----------
    weights_ : np.ndarray of shape (6,) or None
        Non-negative monotone weights w >= 0 for z = [1-IoU, 1-SoliditySim, AR_Err,
        1-EdgeF1, FSVR, sigma_mv].
    feature_scales_ : np.ndarray of shape (6,) or None
        Train-only positive RMS scales used during L2-regularized NNLS fitting.
    lambda_hat_ : float or None
        Calibrated Split-CRC acceptance threshold lambda_hat_alpha (Theorem 2).
    alpha_ : float or None
        Target selective inertial risk budget used in calibration.
    calibration_result_ : CalibrationResult or None
        Full diagnostic summary from the most recent `calibrate` call.
    """

    def __init__(
        self,
        ridge_alpha: float = 1e-2,
        normalize_features: bool = True,
        eps_c: float = 0.05,
        eps_i: float = 0.25,
        max_lambda: float = float("inf"),
    ) -> None:
        if ridge_alpha < 0.0 or not np.isfinite(ridge_alpha):
            raise ValueError(f"ridge_alpha must be finite and >= 0, got {ridge_alpha}.")
        if eps_c <= 0.0 or eps_i <= 0.0:
            raise ValueError("eps_c and eps_i must be strictly positive.")

        self.ridge_alpha: float = float(ridge_alpha)
        self.normalize_features: bool = bool(normalize_features)
        self.eps_c: float = float(eps_c)
        self.eps_i: float = float(eps_i)
        self.max_lambda: float = float(max_lambda)

        self.weights_: NDArray[np.float64] | None = None
        self.feature_scales_: NDArray[np.float64] | None = None
        self._com_scale_: float = float(eps_c)
        self._loss_bound_: float = 1.0

        self.alpha_: float | None = None
        self.lambda_hat_: float | None = None
        self.calibration_result_: CalibrationResult | None = None
        self._geom_residuals_cal_: NDArray[np.float64] | None = None
        self._vlm_std_residuals_cal_: NDArray[np.float64] | None = None

    def _require_fitted(self) -> NDArray[np.float64]:
        if self.weights_ is None:
            raise RuntimeError(
                "CRCPhysRouteCertifier weights are not fitted yet. "
                "Call `fit_weights(z_train, y_train)` first."
            )
        return self.weights_

    def _require_calibrated(self) -> float:
        if self.lambda_hat_ is None:
            raise RuntimeError(
                "CRCPhysRouteCertifier is not calibrated yet. "
                "Call `calibrate(z_cal, losses_cal, alpha)` first."
            )
        return self.lambda_hat_

    def fit_weights(
        self,
        z_train: ArrayLike,
        y_train: ArrayLike,
        *,
        ridge_alpha: float | None = None,
        sample_weight: ArrayLike | None = None,
        target_is_loss: bool = True,
    ) -> CRCPhysRouteCertifier:
        """Fit monotone non-negative ridge weights strictly on `train` objects.

        Parameters
        ----------
        z_train : array-like of shape (n_train, 6)
            Six-feature non-conformity matrix on train objects.
        y_train : array-like of shape (n_train,)
            Regression target on train objects (typically bounded inertial loss l(M)
            in [0, 1], or normalized geometric CoM error ||c_A - c*|| / L).
        ridge_alpha : float, optional
            Override L2 regularization strength; defaults to `self.ridge_alpha`.
        sample_weight : array-like of shape (n_train,), optional
            Non-negative per-sample weights (e.g., inverse view/seed multiplicity
            to weight each object equally).
        target_is_loss : bool, default=True
            If True, treats `y_train` as composite loss in [0, 1] and scales base
            geometric CoM predictions by `eps_c` when forming U_geom residuals.
            If False, treats `y_train` as already in normalized CoM length units.

        Returns
        -------
        self : CRCPhysRouteCertifier
        """
        alpha_reg = self.ridge_alpha if ridge_alpha is None else float(ridge_alpha)
        weights, scales = fit_monotone_ridge_nnls(
            z_train=z_train,
            y_train=y_train,
            ridge_alpha=alpha_reg,
            normalize_features=self.normalize_features,
            sample_weight=sample_weight,
        )
        self.weights_ = weights
        self.feature_scales_ = scales
        self._com_scale_ = self.eps_c if target_is_loss else 1.0
        # Invalidate any stale calibration from previous weights
        self.alpha_ = None
        self.lambda_hat_ = None
        self.calibration_result_ = None
        self._geom_residuals_cal_ = None
        self._vlm_std_residuals_cal_ = None
        return self

    fit = fit_weights

    def score(self, z: ArrayLike) -> NDArray[np.float64] | float:
        """Compute monotone geometric non-conformity score S_geom(M) = w^T z(M)."""
        weights = self._require_fitted()
        arr = np.asarray(z, dtype=np.float64)
        if arr.ndim == 1:
            vec = _validate_feature_array(arr, expect_1d=True)
            return float(np.dot(vec, weights))
        mat = _validate_feature_array(arr, expect_1d=False)
        return (mat @ weights).astype(np.float64)

    def attribute_bottleneck(
        self, z_single: ArrayLike
    ) -> tuple[int, str, dict[str, float]]:
        """Identify dominant failure bottleneck argmax_j (w_j * z_j)."""
        weights = self._require_fitted()
        vec = _validate_feature_array(z_single, expect_1d=True)
        contrib = weights * vec
        idx = int(np.argmax(contrib))
        contrib_map = {
            name: float(val) for name, val in zip(FEATURE_NAMES, contrib)
        }
        return idx, FEATURE_NAMES[idx], contrib_map

    def calibrate(
        self,
        z_cal: ArrayLike,
        losses_cal: ArrayLike,
        alpha: float,
        *,
        topo_ok_cal: ArrayLike | None = None,
        com_errors_cal: ArrayLike | None = None,
        vlm_residuals_cal: ArrayLike | None = None,
        cal_object_ids: Sequence[Any] | ArrayLike | None = None,
        loss_bound: float = 1.0,
    ) -> CalibrationResult:
        """Split-Conformal Risk Control calibration (Theorem 2, exact tie-safe supremum).

        Computes the exact Theorem 2 supremum under left-continuous strict acceptance
        A(lambda) = {M : T(M) = 1 and S_geom(M) < lambda}:
            lambda_hat_alpha = sup { lambda in R : (sum_g L_g(lambda) + B) / (n_obj + 1) <= alpha }
        where B = ``loss_bound`` (default 1.0), and for each exchangeable calibration
        object g (with m_g rows when ``cal_object_ids`` is provided, or m_g = 1 row
        per object otherwise):
            L_g(lambda) = (1 / m_g) * sum_{i in g} l_i * 1{T_i = 1 and S_i < lambda} in [0, B].

        Using strict inequality S_geom < lambda makes lambda -> L_g(lambda) left-continuous
        everywhere, removing any continuity requirement on S_geom unconditionally (Remark 2)
        and guaranteeing finite-sample risk control under object-level exchangeability:
            E[ L_{n+1}(lambda_hat_alpha) ] <= alpha.

        Parameters
        ----------
        z_cal : array-like of shape (n_cal_rows, 6)
            Non-conformity feature matrix on strictly disjoint calibration objects.
        losses_cal : array-like of shape (n_cal_rows,)
            Bounded inertial risk losses l_i in [0, B]. For rows with
            ``topo_ok_cal == False``, non-finite losses are explicitly mapped to B
            (per the l(M) := B convention when T(M) = 0, leaving L_i(lambda) = 0).
        alpha : float
            Target selective risk budget in (0, B).
        topo_ok_cal : array-like of shape (n_cal_rows,), optional
            Boolean topological validity flags T(M_i) in {0, 1}. Defaults to all True.
        com_errors_cal : array-like of shape (n_cal_rows,), optional
            Observed normalized geometric CoM errors ||c_A - c*_geom|| / L for
            calibrating the marginal split-conformal upper bound U_geom(M). When
            omitted, falls back to ``losses_cal * eps_c`` (emitting a UserWarning
            if any loss hits the ceiling B, where the proxy can underestimate true
            CoM error > eps_c).
        vlm_residuals_cal : array-like of shape (n_vlm,), optional
            Optional standardized VLM shift residuals |e_vlm| / sigma_vlm for
            empirical conformal calibration of q_{1-beta}^{VLM}. When omitted,
            uses the one-sided standard normal quantile Phi^{-1}(1 - beta).
        cal_object_ids : array-like of shape (n_cal_rows,), optional
            Object cluster identifiers. When provided and any object has >1 row
            (e.g., multiple paradigms, views, or seeds), performs object-level
            clustered CRC with denominator (n_unique_objects + 1) so Theorem 2's
            exchangeability guarantee is strictly preserved.
        loss_bound : float, default=1.0
            Explicit upper bound B > 0 on the loss domain l(M) in [0, B].

        Returns
        -------
        CalibrationResult
        """
        self._require_fitted()
        if not np.isfinite(loss_bound) or loss_bound <= 0.0:
            raise ValueError(f"loss_bound must be finite and > 0, got {loss_bound}.")
        b_max = float(loss_bound)
        if not (0.0 < alpha < b_max):
            raise ValueError(
                f"Risk budget alpha must lie in (0, loss_bound={b_max}), got {alpha}."
            )

        z = _validate_feature_array(z_cal, expect_1d=False)
        losses = np.asarray(losses_cal, dtype=np.float64).ravel()
        n_rows = z.shape[0]
        if n_rows == 0 or losses.shape[0] != n_rows:
            raise ValueError(
                f"z_cal ({n_rows} rows) and losses_cal ({losses.shape[0]}) must be non-empty and match."
            )

        if topo_ok_cal is None:
            topo = np.ones(n_rows, dtype=bool)
        else:
            topo = np.asarray(topo_ok_cal, dtype=bool).ravel()
            if topo.shape[0] != n_rows:
                raise ValueError("topo_ok_cal length must match z_cal rows.")

        # Explicit bounded loss domain l in [0, B] even when T == 0 (I_cent_hat not in SPD(3))
        if np.any(topo & (~np.isfinite(losses))):
            raise ValueError("losses_cal contains NaN or infinite values on topo_ok=True rows.")
        losses = np.where(topo, losses, np.where(np.isfinite(losses), losses, b_max))

        if np.any(losses < -1e-12) or np.any(losses > b_max + 1e-12):
            raise ValueError(
                f"losses_cal must be bounded in [0, {b_max}] for Theorem 2 CRC."
            )
        losses = np.clip(losses, 0.0, b_max)

        if cal_object_ids is not None:
            obj_ids_arr = np.asarray(cal_object_ids).ravel()
            if obj_ids_arr.shape[0] != n_rows:
                raise ValueError("cal_object_ids length must match z_cal rows.")
            row_weights, n_eff, clustered = _compute_inverse_cluster_weights(obj_ids_arr)
        else:
            obj_ids_arr = None
            row_weights = np.ones(n_rows, dtype=np.float64)
            n_eff = n_rows
            clustered = False

        scores = np.asarray(self.score(z), dtype=np.float64)
        n_valid = int(np.sum(topo))

        # Finite-sample CRC feasibility check: accepting 0 items has exact upper bound B / (n_eff + 1)
        min_possible_bound = b_max / float(n_eff + 1)
        if min_possible_bound > alpha:
            lambda_hat = -float("inf")
            emp_risk = 0.0
            crc_bound = min_possible_bound
            coverage = 0.0
            feasible = False
        elif n_valid == 0:
            lambda_hat = float(self.max_lambda)
            emp_risk = 0.0
            crc_bound = min_possible_bound
            coverage = 0.0
            feasible = True
        else:
            s_valid = scores[topo]
            wl_valid = losses[topo] * row_weights[topo]

            # Deterministic mergesort + atomic tie grouping on unique scores s_(1) < ... < s_(m)
            order = np.argsort(s_valid, kind="mergesort")
            s_sorted = s_valid[order]
            wl_sorted = wl_valid[order]

            unique_scores, starts, counts = np.unique(
                s_sorted, return_index=True, return_counts=True
            )
            # cum_loss[k] is sum_{g} L_g(lambda) for lambda in (s_(k+1), s_(k+2)]
            cum_loss = np.cumsum(wl_sorted)[starts + counts - 1]
            crc_bounds = (cum_loss + b_max) / float(n_eff + 1)

            # Exact Theorem 2 condition (sum_loss + B) / (n_eff + 1) <= alpha (no anti-conservative slack)
            feasible_idx = np.nonzero(crc_bounds <= alpha)[0]
            if feasible_idx.size == 0:
                # Exact supremum when B/(n+1) <= alpha < (wl_(1) + B)/(n+1) is s_(1):
                # under strict acceptance S < lambda_hat, calibration accepted set is empty
                # while future test points with S_test < s_(1) remain eligible.
                lambda_hat = float(min(unique_scores[0], self.max_lambda))
            else:
                k_star = int(feasible_idx[-1])
                if k_star == unique_scores.size - 1:
                    # All valid calibration items satisfy the bound -> supremum is +inf (or max_lambda)
                    lambda_hat = float(self.max_lambda)
                else:
                    # Exact supremum is the next jump point s_(k* + 1); paired with strict
                    # S_geom < lambda_hat, tied points at s_(k* + 1) are never accepted.
                    lambda_hat = float(min(unique_scores[k_star + 1], self.max_lambda))

            accepted = topo & (scores < lambda_hat)
            acc_weighted_loss = float(np.sum(row_weights[accepted] * losses[accepted]))
            emp_risk = acc_weighted_loss / float(n_eff)
            crc_bound = (acc_weighted_loss + b_max) / float(n_eff + 1)
            coverage = float(np.sum(row_weights[accepted]) / float(n_eff))
            feasible = True

        # Store split-conformal residuals for Stage 3 U_geom(M) upper bound
        if com_errors_cal is not None:
            e_cal = np.asarray(com_errors_cal, dtype=np.float64).ravel()
            # Patch #10: finiteness is required only on the rows that enter the Stage-3 residuals
            # (T(M)=1 rows; all rows if none is valid). T(M)=0 rows carry NaN solid-only metrics (Patch #7).
            _used = topo if n_valid > 0 else np.ones(n_rows, dtype=bool)
            if e_cal.shape[0] != n_rows or not np.all(np.isfinite(e_cal[_used])):
                raise ValueError("com_errors_cal must be a finite 1D array matching z_cal.")
        else:
            if np.any(losses >= b_max - 1e-12):
                warnings.warn(
                    "com_errors_cal was omitted while losses_cal contains saturated values "
                    f"(>= {b_max}). The fallback proxy `losses_cal * eps_c` is clipped at "
                    "eps_c and can underestimate true normalized CoM error > eps_c; pass "
                    "explicit `com_errors_cal` for rigorous Stage 3 U_geom calibration.",
                    UserWarning,
                    stacklevel=2,
                )
            e_cal = (losses / b_max) * self.eps_c

        e_hat_cal = scores * self._com_scale_
        res_mask = topo if n_valid > 0 else np.ones(n_rows, dtype=bool)
        raw_residuals = e_cal[res_mask] - e_hat_cal[res_mask]

        if clustered and obj_ids_arr is not None:
            # Collapse to one conservative per-object residual (max over rows of each object)
            # so Stage 3 split-conformal quantile respects object-level exchangeability.
            res_objs = obj_ids_arr[res_mask]
            uniq_res_objs = np.unique(res_objs)
            obj_res = np.array(
                [float(np.max(raw_residuals[res_objs == o])) for o in uniq_res_objs],
                dtype=np.float64,
            )
            self._geom_residuals_cal_ = np.sort(obj_res)
        else:
            self._geom_residuals_cal_ = np.sort(raw_residuals)

        if vlm_residuals_cal is not None:
            vlm_res = np.asarray(vlm_residuals_cal, dtype=np.float64).ravel()
            if vlm_res.size == 0 or not np.all(np.isfinite(vlm_res)) or np.any(vlm_res < 0.0):
                raise ValueError("vlm_residuals_cal must be finite and non-negative.")
            self._vlm_std_residuals_cal_ = np.sort(vlm_res)
        else:
            self._vlm_std_residuals_cal_ = None

        self.alpha_ = float(alpha)
        self.lambda_hat_ = lambda_hat
        self._loss_bound_ = b_max
        self.calibration_result_ = CalibrationResult(
            alpha=float(alpha),
            lambda_hat=lambda_hat,
            n_cal=n_eff,
            n_topo_valid=n_valid,
            empirical_risk=emp_risk,
            crc_upper_bound=crc_bound,
            coverage=coverage,
            feasible=feasible,
            loss_bound=b_max,
            n_cal_rows=n_rows,
            clustered=clustered,
        )
        return self.calibration_result_

    def geometric_com_upper_bound(
        self,
        z_test: ArrayLike,
        *,
        beta: float = 0.1,
    ) -> float:
        """Compute marginal split-conformal geometric CoM error upper bound U_geom(M).

        U_geom(M) = max(0, S_geom(M) * com_scale + q_{1-beta}(e_cal - e_hat_cal)).
        Calibrated marginally over topologically valid (T(M) = 1) calibration objects.
        """
        self._require_calibrated()
        if self._geom_residuals_cal_ is None or self._geom_residuals_cal_.size == 0:
            raise RuntimeError("Geometric calibration residuals are unavailable.")
        s_val = float(self.score(_validate_feature_array(z_test, expect_1d=True)))
        q_resid = _split_conformal_quantile(self._geom_residuals_cal_, beta=beta)
        return float(max(0.0, s_val * self._com_scale_ + q_resid))

    def vlm_quantile(self, beta: float = 0.1) -> float:
        """Return one-sided (1 - beta) VLM dispersion quantile q_{1-beta}^{VLM}.

        Uses empirical split-conformal residuals when calibrated via
        ``vlm_residuals_cal``; otherwise falls back to the parametric Gaussian
        quantile Phi^{-1}(1 - beta).
        """
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must lie in (0, 1), got {beta}.")
        if self._vlm_std_residuals_cal_ is not None:
            return _split_conformal_quantile(self._vlm_std_residuals_cal_, beta=beta)
        return float(norm.ppf(1.0 - beta))

    def route_inference(
        self,
        z_test: ArrayLike,
        topo_ok: bool,
        c_mode_a: ArrayLike,
        c_mode_b1: ArrayLike,
        obj_length: float,
        sigma_vlm: float,
        beta: float = 0.1,
        *,
        joint_confidence: bool = True,
    ) -> RouteInferenceResult:
        """Run Stage 2 certification & Stage 3 uncertainty-gated selective physics routing.

        Parameters
        ----------
        z_test : array-like of shape (6,)
            Six-feature non-conformity vector [1-IoU, 1-SoliditySim, AR_Err,
            1-EdgeF1, FSVR, sigma_mv].
        topo_ok : bool
            Hard manifold & cavity topological validity flag T(M) in {0, 1}.
        c_mode_a : array-like of shape (3,)
            Homogeneous 3D center-of-mass estimate c_hat_A.
        c_mode_b1 : array-like of shape (3,)
            VLM semantic-density 3D center-of-mass estimate c_hat_B1.
        obj_length : float
            Characteristic object length L > 0 (meters or consistent units with CoM).
        sigma_vlm : float
            Multi-view VLM part-density CoM dispersion sigma_hat_VLM >= 0
            (in normalized length units matching delta_B1 = ||c_B1 - c_A|| / L).
        beta : float, default=0.1
            Target failure probability for Stage 3 routing confidence bounds.
        joint_confidence : bool, default=True
            If True (recommended), applies a Bonferroni beta / 2 union-bound split
            to both U_geom(M) and q^{VLM} so the simultaneous routing bound holds
            at joint confidence 1 - beta. If False, evaluates each component at
            marginal level 1 - beta.

        Returns
        -------
        RouteInferenceResult
            Contains `decision` ('REJECT/REPAIR', 'MODE_A', or 'MODE_B1'),
            smooth uncertainty-gated shrinkage estimate `c_shrunk`,
            bottleneck attribution `argmax_j w_j z_j`, and all routing diagnostics.
        """
        lambda_hat = self._require_calibrated()
        vec = _validate_feature_array(z_test, expect_1d=True)

        c_a = np.asarray(c_mode_a, dtype=np.float64).ravel()
        c_b1 = np.asarray(c_mode_b1, dtype=np.float64).ravel()
        if c_a.shape != (3,) or c_b1.shape != (3,):
            raise ValueError(
                f"c_mode_a and c_mode_b1 must be 3D vectors, got {c_a.shape} and {c_b1.shape}."
            )
        if not (np.all(np.isfinite(c_a)) and np.all(np.isfinite(c_b1))):
            raise ValueError("c_mode_a and c_mode_b1 must contain finite coordinates.")
        if not np.isfinite(obj_length) or obj_length <= 0.0:
            raise ValueError(f"obj_length must be finite and > 0, got {obj_length}.")
        if not np.isfinite(sigma_vlm) or sigma_vlm < 0.0:
            raise ValueError(f"sigma_vlm must be finite and >= 0, got {sigma_vlm}.")
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must lie in (0, 1), got {beta}.")

        s_geom = float(self.score(vec))
        b_idx, b_feat, contrib_map = self.attribute_bottleneck(vec)
        topo_flag = bool(topo_ok)
        # Strict inequality S_geom < lambda_hat ensures unconditional tie-safety (Remark 2)
        score_ok = bool(s_geom < lambda_hat)
        certified = topo_flag and score_ok

        beta_comp = 0.5 * beta if joint_confidence else beta
        delta_b1 = float(np.linalg.norm(c_b1 - c_a) / float(obj_length))
        q_vlm = self.vlm_quantile(beta=beta_comp)
        u_geom = self.geometric_com_upper_bound(vec, beta=beta_comp)
        total_uncertainty = u_geom + q_vlm * float(sigma_vlm)
        routing_margin = delta_b1 - total_uncertainty

        if not certified:
            if (not topo_flag) and (not score_ok):
                reason = "topology_and_conformal_failed"
            elif not topo_flag:
                reason = "topology_failed"
            else:
                reason = "conformal_score_exceeded"

            return RouteInferenceResult(
                decision=RouteDecision.REJECT_REPAIR,
                certified=False,
                score=s_geom,
                lambda_hat=lambda_hat,
                topo_ok=topo_flag,
                bottleneck_index=b_idx,
                bottleneck_feature=b_feat,
                feature_contributions=contrib_map,
                rejection_reason=reason,
                delta_b1=delta_b1,
                u_geom=u_geom,
                q_vlm=q_vlm,
                sigma_vlm=float(sigma_vlm),
                routing_margin=routing_margin,
                shrinkage_gamma=0.0,
                c_selected=None,
                c_shrunk=None,
            )

        # Positive-part uncertainty-gated shrinkage:
        #   gamma = clip((delta_B1 - U_geom - q^VLM * sigma_VLM) / delta_B1, 0, 1)
        # Exact boundary consistency: gamma > 0 iff routing_margin > 0 (MODE_B1).
        if routing_margin > 0.0 and delta_b1 > 1e-12:
            gamma = float(np.clip(routing_margin / delta_b1, 0.0, 1.0))
            decision = RouteDecision.MODE_B1
            c_selected = c_b1.copy()
        else:
            gamma = 0.0
            decision = RouteDecision.MODE_A
            c_selected = c_a.copy()

        c_shrunk = ((1.0 - gamma) * c_a + gamma * c_b1).astype(np.float64)

        return RouteInferenceResult(
            decision=decision,
            certified=True,
            score=s_geom,
            lambda_hat=lambda_hat,
            topo_ok=topo_flag,
            bottleneck_index=b_idx,
            bottleneck_feature=b_feat,
            feature_contributions=contrib_map,
            rejection_reason=None,
            delta_b1=delta_b1,
            u_geom=u_geom,
            q_vlm=q_vlm,
            sigma_vlm=float(sigma_vlm),
            routing_margin=routing_margin,
            shrinkage_gamma=gamma,
            c_selected=c_selected,
            c_shrunk=c_shrunk,
        )

    def evaluate_risk_coverage(
        self,
        z: ArrayLike,
        losses: ArrayLike,
        topo_ok: ArrayLike | None = None,
    ) -> RiskCoverageResult:
        """Compute Risk-Coverage curve and AURC using the fitted non-conformity score."""
        scores = np.asarray(self.score(z), dtype=np.float64)
        return compute_risk_coverage_curve(
            scores=scores, losses=losses, topo_ok=topo_ok, loss_bound=self._loss_bound_
        )

    @classmethod
    def nested_object_cv(
        cls,
        z: ArrayLike,
        losses: ArrayLike,
        object_ids: Sequence[Any] | ArrayLike,
        alpha: float,
        *,
        topo_ok: ArrayLike | None = None,
        com_errors: ArrayLike | None = None,
        stratify_labels: Sequence[Any] | ArrayLike | None = None,
        n_outer_folds: int = 5,
        n_inner_folds: int = 4,
        cal_fraction: float = 0.35,
        ridge_alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
        normalize_features: bool = True,
        eps_c: float = 0.05,
        eps_i: float = 0.25,
        loss_bound: float = 1.0,
        fail_threshold: float = 1.0,
        random_state: int = 42,
    ) -> NestedCVResult:
        """Zero-leakage object-level nested k-fold cross-validation.

        Guarantees that all views, seeds, or paradigms sharing an `object_id` reside in
        the exact same split AND that calibration/evaluation strictly preserve
        object-level exchangeability (Theorem 2) via cluster-weighted CRC with
        denominator (n_cal_objects + 1) whenever multiple rows share an `object_id`.

        Within each outer fold:
          1. Outer train+cal objects are partitioned at the object level into strictly
             disjoint `fit_train` and `cal` sets.
          2. `ridge_alpha` is tuned via inner object-level CV on `fit_train` only
             (with inverse-multiplicity object weighting).
          3. Monotone NNLS weights are fitted on `fit_train`, then object-level
             Split-CRC threshold `lambda_hat` is calibrated on `cal` using
             ``cal_object_ids=obj_arr[cal_idx]``.
          4. Outer `test` objects are scored and certified once under strict
             ``test_scores < cal_res.lambda_hat``, with object-weighted selective
             risk/coverage and per-fold AUROC mean/SD reported alongside pooled OOF AUROC.
        """
        z_arr = _validate_feature_array(z, expect_1d=False)
        l_arr = np.asarray(losses, dtype=np.float64).ravel()
        obj_arr = np.asarray(object_ids).ravel()
        n = z_arr.shape[0]

        if l_arr.shape[0] != n or obj_arr.shape[0] != n:
            raise ValueError("z, losses, and object_ids must have identical length.")
        if not np.isfinite(loss_bound) or loss_bound <= 0.0:
            raise ValueError(f"loss_bound must be finite and > 0, got {loss_bound}.")
        if not (0.0 < alpha < loss_bound):
            raise ValueError(
                f"alpha must lie in (0, loss_bound={loss_bound}), got {alpha}."
            )
        if not (0.05 < cal_fraction < 0.8):
            raise ValueError(f"cal_fraction must lie in (0.05, 0.8), got {cal_fraction}.")
        if len(ridge_alphas) == 0:
            raise ValueError("ridge_alphas must be non-empty.")

        if topo_ok is None:
            topo_arr = np.ones(n, dtype=bool)
        else:
            topo_arr = np.asarray(topo_ok, dtype=bool).ravel()
            if topo_arr.shape[0] != n:
                raise ValueError("topo_ok length must match z.")

        # Explicit bounded loss domain l in [0, B] even when T == 0
        if np.any(topo_arr & (~np.isfinite(l_arr))):
            raise ValueError("losses contains NaN or infinite values on topo_ok=True rows.")
        l_arr = np.where(topo_arr, l_arr, np.where(np.isfinite(l_arr), l_arr, float(loss_bound)))
        l_arr = np.clip(l_arr, 0.0, float(loss_bound))

        com_arr: NDArray[np.float64] | None = None
        if com_errors is not None:
            com_arr = np.asarray(com_errors, dtype=np.float64).ravel()
            if com_arr.shape[0] != n:
                raise ValueError("com_errors length must match z.")

        unique_objs = np.unique(obj_arr)
        is_clustered_dataset = bool(unique_objs.size < n)
        if unique_objs.size < n_outer_folds:
            raise ValueError(
                f"Need at least {n_outer_folds} unique objects for {n_outer_folds}-fold CV, "
                f"found {unique_objs.size}."
            )

        rng = np.random.default_rng(random_state)

        # Build outer object-level splits
        if stratify_labels is not None:
            strat_arr = np.asarray(stratify_labels).ravel()
            if strat_arr.shape[0] != n:
                raise ValueError("stratify_labels length must match z.")
            outer_splitter = StratifiedGroupKFold(
                n_splits=n_outer_folds, shuffle=True, random_state=random_state
            )
            outer_splits = list(outer_splitter.split(z_arr, strat_arr, groups=obj_arr))
        else:
            # Deterministically permute group IDs before GroupKFold so folds are randomized
            perm_map = {
                obj: int(idx)
                for idx, obj in enumerate(rng.permutation(unique_objs))
            }
            shuffled_groups = np.array([perm_map[o] for o in obj_arr], dtype=np.int64)
            outer_splitter = GroupKFold(n_splits=n_outer_folds)
            outer_splits = list(outer_splitter.split(z_arr, l_arr, groups=shuffled_groups))

        oof_scores = np.full(n, np.nan, dtype=np.float64)
        oof_accepted = np.zeros(n, dtype=bool)
        oof_lambda_hats = np.full(n, np.nan, dtype=np.float64)
        fold_results: list[FoldCVResult] = []

        for fold_idx, (dev_idx, test_idx) in enumerate(outer_splits):
            dev_objs = np.unique(obj_arr[dev_idx])
            n_dev_objs = dev_objs.size
            if n_dev_objs < 3:
                raise ValueError(
                    f"Outer fold {fold_idx} has only {n_dev_objs} development objects; "
                    "need >= 3 for disjoint train/cal split."
                )

            n_cal_objs = max(1, min(n_dev_objs - 2, int(round(n_dev_objs * cal_fraction))))
            perm_dev = rng.permutation(dev_objs)
            cal_objs = set(perm_dev[:n_cal_objs].tolist())

            cal_mask = np.isin(obj_arr[dev_idx], list(cal_objs))
            cal_idx = dev_idx[cal_mask]
            train_idx = dev_idx[~cal_mask]

            train_objs = np.unique(obj_arr[train_idx])
            eff_inner_folds = min(n_inner_folds, int(train_objs.size))

            # Inverse-multiplicity object weights for training & inner CV
            train_obj_weights, _, _ = _compute_inverse_cluster_weights(obj_arr[train_idx])

            # Inner object-level CV strictly on `train_idx` to choose ridge_alpha
            best_ridge = float(ridge_alphas[0])
            if len(ridge_alphas) > 1 and eff_inner_folds >= 2:
                inner_splitter = GroupKFold(n_splits=eff_inner_folds)
                inner_splits = list(
                    inner_splitter.split(
                        z_arr[train_idx], l_arr[train_idx], groups=obj_arr[train_idx]
                    )
                )
                best_mse = float("inf")
                for cand_alpha in ridge_alphas:
                    se_sum = 0.0
                    weight_sum = 0.0
                    for in_tr, in_va in inner_splits:
                        tr_abs = train_idx[in_tr]
                        va_abs = train_idx[in_va]
                        w_tr, _, _ = _compute_inverse_cluster_weights(obj_arr[tr_abs])
                        w_va, _, _ = _compute_inverse_cluster_weights(obj_arr[va_abs])
                        w_in, _ = fit_monotone_ridge_nnls(
                            z_arr[tr_abs],
                            l_arr[tr_abs],
                            ridge_alpha=float(cand_alpha),
                            normalize_features=normalize_features,
                            sample_weight=w_tr,
                        )
                        preds = z_arr[va_abs] @ w_in
                        se_sum += float(np.sum(w_va * ((preds - l_arr[va_abs]) ** 2)))
                        weight_sum += float(np.sum(w_va))
                    mse = se_sum / max(1e-12, weight_sum)
                    if mse < best_mse:
                        best_mse = mse
                        best_ridge = float(cand_alpha)

            # Fit final weights on `train_idx`, calibrate on disjoint `cal_idx` at object level
            model = cls(
                ridge_alpha=best_ridge,
                normalize_features=normalize_features,
                eps_c=eps_c,
                eps_i=eps_i,
            )
            model.fit_weights(
                z_arr[train_idx], l_arr[train_idx], sample_weight=train_obj_weights
            )
            cal_res = model.calibrate(
                z_arr[cal_idx],
                l_arr[cal_idx],
                alpha=alpha,
                topo_ok_cal=topo_arr[cal_idx],
                com_errors_cal=None if com_arr is None else com_arr[cal_idx],
                cal_object_ids=obj_arr[cal_idx],
                loss_bound=loss_bound,
            )

            test_scores = np.asarray(model.score(z_arr[test_idx]), dtype=np.float64)
            # Strict inequality matches Theorem 2 / Remark 2 left-continuous acceptance
            test_accepted = topo_arr[test_idx] & (test_scores < cal_res.lambda_hat)
            test_losses = l_arr[test_idx]

            oof_scores[test_idx] = test_scores
            oof_accepted[test_idx] = test_accepted
            oof_lambda_hats[test_idx] = cal_res.lambda_hat

            # Object-weighted selective risk & coverage (exact match to object-level CRC)
            test_row_w, n_test_objs, _ = _compute_inverse_cluster_weights(obj_arr[test_idx])
            fold_emp_risk = float(
                np.sum(test_row_w[test_accepted] * test_losses[test_accepted])
                / float(n_test_objs)
            )
            fold_cov = float(np.sum(test_row_w[test_accepted]) / float(n_test_objs))

            # Failure AUROC (higher score = higher failure risk; topo_ok=False gets +inf rank)
            y_fail = (test_losses >= fail_threshold - 1e-12) | (~topo_arr[test_idx])
            if np.unique(y_fail).size == 2:
                finite_max = float(np.max(test_scores)) if test_scores.size > 0 else 1.0
                rank_scores = np.where(topo_arr[test_idx], test_scores, finite_max + 1.0)
                fold_auroc: float | None = float(roc_auc_score(y_fail, rank_scores))
            else:
                fold_auroc = None

            fold_rc = compute_risk_coverage_curve(
                test_scores, test_losses, topo_ok=topo_arr[test_idx], loss_bound=loss_bound
            )
            fold_results.append(
                FoldCVResult(
                    fold=fold_idx,
                    n_train_objects=int(train_objs.size),
                    n_cal_objects=int(len(cal_objs)),
                    n_test_objects=n_test_objs,
                    n_test_samples=int(test_idx.size),
                    selected_ridge_alpha=best_ridge,
                    lambda_hat=cal_res.lambda_hat,
                    empirical_risk=fold_emp_risk,
                    coverage=fold_cov,
                    auroc=fold_auroc,
                    aurc=fold_rc.aurc,
                    oracle_aurc=fold_rc.oracle_aurc,
                    e_aurc=fold_rc.e_aurc,
                )
            )

        all_row_w, n_total_objs, _ = _compute_inverse_cluster_weights(obj_arr)
        overall_emp_risk = float(
            np.sum(all_row_w[oof_accepted] * l_arr[oof_accepted]) / float(n_total_objs)
        )
        overall_cov = float(np.sum(all_row_w[oof_accepted]) / float(n_total_objs))

        y_fail_all = (l_arr >= fail_threshold - 1e-12) | (~topo_arr)
        if np.unique(y_fail_all).size == 2:
            rank_all = np.where(topo_arr, oof_scores, float(np.max(oof_scores)) + 1.0)
            overall_auroc: float | None = float(roc_auc_score(y_fail_all, rank_all))
        else:
            overall_auroc = None

        valid_fold_aurocs = [fr.auroc for fr in fold_results if fr.auroc is not None]
        if valid_fold_aurocs:
            mean_fold_auroc: float | None = float(np.mean(valid_fold_aurocs))
            sd_fold_auroc: float | None = (
                float(np.std(valid_fold_aurocs, ddof=1))
                if len(valid_fold_aurocs) > 1
                else 0.0
            )
        else:
            mean_fold_auroc = None
            sd_fold_auroc = None

        overall_rc = compute_risk_coverage_curve(
            oof_scores, l_arr, topo_ok=topo_arr, loss_bound=loss_bound
        )

        return NestedCVResult(
            alpha=float(alpha),
            n_outer_folds=n_outer_folds,
            fold_results=tuple(fold_results),
            oof_scores=oof_scores,
            oof_accepted=oof_accepted,
            oof_lambda_hats=oof_lambda_hats,
            overall_empirical_risk=overall_emp_risk,
            overall_coverage=overall_cov,
            overall_auroc=overall_auroc,
            risk_coverage=overall_rc,
            mean_fold_auroc=mean_fold_auroc,
            sd_fold_auroc=sd_fold_auroc,
            clustered_calibration=is_clustered_dataset,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted and calibrated certifier state (for frozen Track B -> Track A transfer)."""
        return {
            "feature_names": list(FEATURE_NAMES),
            "ridge_alpha": self.ridge_alpha,
            "normalize_features": self.normalize_features,
            "eps_c": self.eps_c,
            "eps_i": self.eps_i,
            "max_lambda": self.max_lambda,
            "com_scale": self._com_scale_,
            "loss_bound": self._loss_bound_,
            "weights": None if self.weights_ is None else self.weights_.tolist(),
            "feature_scales": (
                None if self.feature_scales_ is None else self.feature_scales_.tolist()
            ),
            "alpha": self.alpha_,
            "lambda_hat": self.lambda_hat_,
            "calibration_result": (
                None if self.calibration_result_ is None else asdict(self.calibration_result_)
            ),
            "geom_residuals_cal": (
                None
                if self._geom_residuals_cal_ is None
                else self._geom_residuals_cal_.tolist()
            ),
            "vlm_std_residuals_cal": (
                None
                if self._vlm_std_residuals_cal_ is None
                else self._vlm_std_residuals_cal_.tolist()
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CRCPhysRouteCertifier:
        """Restore a serialized CRCPhysRouteCertifier."""
        obj = cls(
            ridge_alpha=float(payload["ridge_alpha"]),
            normalize_features=bool(payload["normalize_features"]),
            eps_c=float(payload["eps_c"]),
            eps_i=float(payload["eps_i"]),
            max_lambda=float(payload["max_lambda"]),
        )
        obj._com_scale_ = float(payload.get("com_scale", obj.eps_c))
        obj._loss_bound_ = float(payload.get("loss_bound", 1.0))
        if payload.get("weights") is not None:
            obj.weights_ = np.asarray(payload["weights"], dtype=np.float64)
        if payload.get("feature_scales") is not None:
            obj.feature_scales_ = np.asarray(payload["feature_scales"], dtype=np.float64)
        obj.alpha_ = None if payload.get("alpha") is None else float(payload["alpha"])
        obj.lambda_hat_ = (
            None if payload.get("lambda_hat") is None else float(payload["lambda_hat"])
        )
        if payload.get("calibration_result") is not None:
            obj.calibration_result_ = CalibrationResult(**payload["calibration_result"])
        if payload.get("geom_residuals_cal") is not None:
            obj._geom_residuals_cal_ = np.asarray(
                payload["geom_residuals_cal"], dtype=np.float64
            )
        if payload.get("vlm_std_residuals_cal") is not None:
            obj._vlm_std_residuals_cal_ = np.asarray(
                payload["vlm_std_residuals_cal"], dtype=np.float64
            )
        return obj

    def save_json(self, path: str | Path) -> Path:
        """Persist frozen certifier state as JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> CRCPhysRouteCertifier:
        """Load frozen certifier state from JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


__all__ = [
    "FEATURE_NAMES",
    "NUM_FEATURES",
    "RouteDecision",
    "CalibrationResult",
    "RiskCoverageResult",
    "RouteInferenceResult",
    "FoldCVResult",
    "NestedCVResult",
    "CRCPhysRouteCertifier",
    "build_nonconformity_vector",
    "build_nonconformity_matrix",
    "log_euclidean_spd_distance",
    "compute_inertial_loss",
    "fit_monotone_ridge_nnls",
    "compute_risk_coverage_curve",
]
