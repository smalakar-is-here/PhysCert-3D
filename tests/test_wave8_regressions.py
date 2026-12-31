"""Wave 8 Pytest Regression & Edge-Case Guardian Suite for PhysCert-3D / CRC-PhysRoute.

Targeted regression tests locking down Wave 6/7/8 invariants across:
  1. Portable `data/fydp20/` CSV loading, environment override, and SHA-256 verification.
  2. `crc_physroute.py` exact finite-sample `(sum_loss + B)/(n + 1) <= alpha` threshold,
     strict `<` tie-safety, and `T == 0` bounded loss (`ell = B`, never accepted).
  3. `closure_and_fsvr.py` single-component watertight check (rejecting disconnected
     2-component meshes and pinch-vertex non-manifold meshes) + runner delegation.
  4. `mode_b1_vlm.py` density plausibility bounds against extreme hallucinated densities
     and fail-fast guard against `dry_run=False` with offline client.
  5. `runner_neus_and_dust3r.py` & `runner_2dgs_gsplat.py` strict `RuntimeError` on
     `dry_run=False` when GPU dependencies are unavailable (zero silent synthetic fallback).
  6. `notebooks/PhysCert3D_H200_Kaggle_Runner.ipynb` valid nbformat 4 schema, zero Python
     syntax errors across all code cells, and zero hardcoded `/working_dir/` paths.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from physcert3d.certifier.crc_physroute import (
    CRCPhysRouteCertifier,
    compute_inertial_loss,
    compute_risk_coverage_curve,
)
from physcert3d.data.fydp20_adapter import (
    DEFAULT_NEUS_V6_CSV_PATH,
    DEFAULT_V4_CSV_PATH,
    load_and_merge_fydp20,
    resolve_fydp20_csv_path,
    run_real_data_audit_summary,
)
from physcert3d.geometry.closure_and_fsvr import verify_topological_manifold
from physcert3d.paradigms import runner_neus_and_dust3r
from physcert3d.paradigms.runner_2dgs_gsplat import (
    Runner2DGSConfig,
    Runner2DGSGsplat,
    ViewSample,
)
from physcert3d.paradigms.runner_neus_and_dust3r import (
    SceneInput,
    check_mesh_watertight,
    resolve_device,
    run_dust3r_mast3r,
    run_neus_facto,
)
from physcert3d.physics.mode_b1_vlm import (
    MATERIAL_DENSITY_PLAUSIBILITY_BOUNDS_KG_M3,
    TRACK_B_TABLE_DECOUPLED,
    ModeB1VLMEstimator,
    OfflineDeterministicMaskExtractor,
    OfflineDeterministicVLMClient,
    VLMObservation,
    fuse_part_observations,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "PhysCert3D_H200_Kaggle_Runner.ipynb"

EXPECTED_V4_CSV_SHA256 = (
    "71676464dcac8b37b9d2aaab46fc89d4ccac2d79a4cd03ccc0a5c55c77cae9d4"
)
EXPECTED_NEUS_V6_CSV_SHA256 = (
    "9570a8f1e909995c05fcba8b1c4f481f719c08b5d296c981c66627cc86f48b28"
)


# =============================================================================
# Geometry Helpers (Outward-Oriented Unit Cube Primitives)
# =============================================================================


def _make_unit_cube(
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return an outward-oriented, watertight, single-component unit cube."""
    ox, oy, oz = offset
    verts = (
        np.array(
            [
                [0.0, 0.0, 0.0],  # 0
                [1.0, 0.0, 0.0],  # 1
                [1.0, 1.0, 0.0],  # 2
                [0.0, 1.0, 0.0],  # 3
                [0.0, 0.0, 1.0],  # 4
                [1.0, 0.0, 1.0],  # 5
                [1.0, 1.0, 1.0],  # 6
                [0.0, 1.0, 1.0],  # 7
            ],
            dtype=np.float64,
        )
        * float(scale)
        + np.array([ox, oy, oz], dtype=np.float64)
    )
    faces = np.array(
        [
            # -Z face
            [0, 2, 1],
            [0, 3, 2],
            # +Z face
            [4, 5, 6],
            [4, 6, 7],
            # -Y face
            [0, 1, 5],
            [0, 5, 4],
            # +Y face
            [2, 3, 7],
            [2, 7, 6],
            # -X face
            [0, 4, 7],
            [0, 7, 3],
            # +X face
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_minimal_view_sample(view_id: str = "v00") -> ViewSample:
    """Create a minimal synthetic ViewSample for testing runner fail-fast guards."""
    h, w = 16, 16
    K = np.array([[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    w2c = np.eye(4, dtype=np.float64)
    w2c[2, 3] = 2.0
    img = np.zeros((h, w, 3), dtype=np.float32)
    mask = np.ones((h, w), dtype=np.float32)
    return ViewSample(
        view_id=view_id,
        split="train",
        K=K,
        w2c=w2c,
        width=w,
        height=h,
        image=img,
        mask=mask,
    )


# =============================================================================
# 1. Portable data/fydp20/ CSV Loading & SHA-256 Verification
# =============================================================================


def test_portable_fydp20_csv_loading_and_sha256_integrity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bundled FYDP-20 CSVs resolve portably under data/fydp20/ with exact SHA-256 digests."""
    expected_dir = (REPO_ROOT / "data" / "fydp20").resolve()
    assert DEFAULT_V4_CSV_PATH.resolve().parent == expected_dir
    assert DEFAULT_NEUS_V6_CSV_PATH.resolve().parent == expected_dir
    assert DEFAULT_V4_CSV_PATH.is_file()
    assert DEFAULT_NEUS_V6_CSV_PATH.is_file()

    v4_sha = hashlib.sha256(DEFAULT_V4_CSV_PATH.read_bytes()).hexdigest()
    v6_sha = hashlib.sha256(DEFAULT_NEUS_V6_CSV_PATH.read_bytes()).hexdigest()
    assert v4_sha == EXPECTED_V4_CSV_SHA256
    assert v6_sha == EXPECTED_NEUS_V6_CSV_SHA256

    merged = load_and_merge_fydp20(strict=True)
    assert len(merged) == 20
    assert merged["object"].nunique() == 10
    assert (
        merged["photos_inspected"]
        == merged["valid_unique_photos"] + merged["exact_sha256_duplicates"]
    ).all()

    summary = run_real_data_audit_summary(merged)
    sha_audit = summary["sha256_duplicate_audit"]
    assert sha_audit["total_exact_sha256_duplicates"] == int(
        merged["exact_sha256_duplicates"].sum()
    )

    # Verify PHYSCERT3D_FYDP20_DIR portable override works
    custom_dir = tmp_path / "fydp20_override"
    custom_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DEFAULT_V4_CSV_PATH, custom_dir / DEFAULT_V4_CSV_PATH.name)
    monkeypatch.setenv("PHYSCERT3D_FYDP20_DIR", str(custom_dir))
    resolved = resolve_fydp20_csv_path(DEFAULT_V4_CSV_PATH.name)
    assert resolved.resolve() == (custom_dir / DEFAULT_V4_CSV_PATH.name).resolve()


# =============================================================================
# 2. CRC-PhysRoute Exact Finite-Sample Threshold, Tie-Safety & T == 0 Loss
# =============================================================================


def test_crc_exact_finite_sample_threshold_no_slack() -> None:
    """Verify exact (sum_loss + B)/(n + 1) <= alpha boundary across all 4 regimes."""
    # n = 9 calibration items (n + 1 = 10), B = 1.0, identity linear score via 1st feature
    n = 9
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
    losses = np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    z_cal = np.zeros((n, 6), dtype=np.float64)
    z_cal[:, 0] = scores

    def _fresh_cert() -> CRCPhysRouteCertifier:
        cert = CRCPhysRouteCertifier(normalize_features=False)
        cert.weights_ = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cert.bias_ = 0.0
        return cert

    # Regime 1: B/(n+1) = 0.10 > alpha = 0.09 -> lambda_hat = -inf (reject all)
    res_infeasible = _fresh_cert().calibrate(
        z_cal, losses, alpha=0.09, com_errors_cal=np.zeros(n), loss_bound=1.0
    )
    assert res_infeasible.lambda_hat == -math.inf

    # Regime 2: Exact boundary for k=2 (indices 0,1,2 -> sum_loss = 0.5, bound = (0.5 + 1.0)/10 = 0.15)
    # Under strict `<`, supremum is unique_scores[3] = 0.4 so {0.1, 0.2, 0.3} are accepted.
    res_exact = _fresh_cert().calibrate(
        z_cal, losses, alpha=0.15, com_errors_cal=np.zeros(n), loss_bound=1.0
    )
    assert math.isclose(res_exact.lambda_hat, 0.4, rel_tol=0.0, abs_tol=1e-12)

    # Just below 0.15 (no +1e-15 slack allowed): k=2 is infeasible -> k_star=1 -> lambda_hat = unique_scores[2] = 0.3
    res_strict = _fresh_cert().calibrate(
        z_cal, losses, alpha=0.15 - 1e-9, com_errors_cal=np.zeros(n), loss_bound=1.0
    )
    assert math.isclose(res_strict.lambda_hat, 0.3, rel_tol=0.0, abs_tol=1e-12)

    # Regime 3: B/(n+1) <= alpha but even k=0 infeasible (first item has loss=1.0 -> bound=0.20 > 0.12)
    losses_high_first = np.ones(n, dtype=np.float64)
    res_min_score = _fresh_cert().calibrate(
        z_cal, losses_high_first, alpha=0.12, com_errors_cal=np.zeros(n), loss_bound=1.0
    )
    assert math.isclose(res_min_score.lambda_hat, 0.1, rel_tol=0.0, abs_tol=1e-12)

    # Regime 4: All items feasible -> lambda_hat = +inf
    res_all = _fresh_cert().calibrate(
        z_cal, np.zeros(n), alpha=0.20, com_errors_cal=np.zeros(n), loss_bound=1.0
    )
    assert res_all.lambda_hat == math.inf


def test_crc_tie_safety_strict_less_than_acceptance() -> None:
    """Tied calibration scores must enforce strict `<` acceptance (s == lambda_hat rejected)."""
    # 9 items: 3 tied at 0.2 (loss=0.0), 3 tied at 0.5 (loss=1.0), 3 tied at 0.8 (loss=1.0)
    scores = np.array([0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.8, 0.8, 0.8], dtype=np.float64)
    losses = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    z_cal = np.zeros((9, 6), dtype=np.float64)
    z_cal[:, 0] = scores

    cert = CRCPhysRouteCertifier(normalize_features=False)
    cert.weights_ = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cert.bias_ = 0.0
    # At alpha=0.20: accepting 0.2 gives (0 + 1)/10 = 0.10 <= 0.20;
    # accepting 0.5 gives (3 + 1)/10 = 0.40 > 0.20 -> lambda_hat = 0.5.
    cal = cert.calibrate(z_cal, losses, alpha=0.20, com_errors_cal=np.zeros(9), loss_bound=1.0)
    assert math.isclose(cal.lambda_hat, 0.5, rel_tol=0.0, abs_tol=1e-12)

    # Boundary tie s_test == 0.5 MUST be rejected (strict `<`)
    z_tie = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    r_tie = cert.route_inference(
        z_tie, topo_ok=True, c_mode_a=np.zeros(3), c_mode_b1=np.zeros(3), obj_length=0.2, sigma_vlm=0.01
    )
    assert r_tie.certified is False

    # Strictly below threshold s_test = 0.4999 MUST be accepted
    z_below = np.array([0.4999, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    r_below = cert.route_inference(
        z_below, topo_ok=True, c_mode_a=np.zeros(3), c_mode_b1=np.zeros(3), obj_length=0.2, sigma_vlm=0.01
    )
    assert r_below.certified is True


def test_crc_topo_fail_bounded_loss_T_eq_0() -> None:
    """T == 0 assigns bounded loss B, contributes 0 to accepted risk, and always rejects."""
    com_err = np.array([0.0, 0.0, 0.02], dtype=np.float64)
    inertia_err = np.array([0.0, 0.0, 0.05], dtype=np.float64)
    topo_ok = np.array([False, True, True], dtype=bool)

    losses_b1 = compute_inertial_loss(
        com_err, inertia_err, eps_c=0.05, eps_i=0.25, topo_ok=topo_ok, loss_bound=1.0
    )
    assert math.isclose(float(losses_b1[0]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(losses_b1[1]), 0.0, abs_tol=1e-12)

    losses_b2 = compute_inertial_loss(
        com_err, inertia_err, eps_c=0.05, eps_i=0.25, topo_ok=topo_ok, loss_bound=2.0
    )
    assert math.isclose(float(losses_b2[0]), 2.0, abs_tol=1e-12)

    # Risk-coverage curve: T == 0 item has lowest score 0.01 yet must never be accepted
    scores = np.array([0.01, 0.20, 0.40], dtype=np.float64)
    rc = compute_risk_coverage_curve(scores, losses_b1, topo_ok=topo_ok, loss_bound=1.0)
    assert rc.coverages.max() <= (2.0 / 3.0) + 1e-12
    assert rc.max_coverage <= (2.0 / 3.0) + 1e-12

    # Calibration & inference: T == 0 is excluded from acceptance set even when s_test < lambda_hat
    z_cal = np.zeros((5, 6), dtype=np.float64)
    z_cal[:, 0] = np.array([0.01, 0.1, 0.2, 0.3, 0.4])
    topo_cal = np.array([False, True, True, True, True], dtype=bool)
    losses_cal = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cert = CRCPhysRouteCertifier(normalize_features=False)
    cert.weights_ = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cert.bias_ = 0.0
    cal = cert.calibrate(
        z_cal,
        losses_cal,
        alpha=0.20,
        topo_ok_cal=topo_cal,
        com_errors_cal=np.zeros(5),
        loss_bound=1.0,
    )
    # Only the 4 valid items have loss 0.0; (0 + 1)/(5 + 1) = 1/6 <= 0.20 -> lambda_hat = +inf
    assert cal.lambda_hat == math.inf

    r_topo_fail = cert.route_inference(
        np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0]),
        topo_ok=False,
        c_mode_a=np.zeros(3),
        c_mode_b1=np.zeros(3),
        obj_length=0.2,
        sigma_vlm=0.01,
    )
    assert r_topo_fail.certified is False


# =============================================================================
# 3. Closure & FSVR Single-Component Watertight & Pinch-Vertex Checks
# =============================================================================


def test_closure_single_component_watertight_rejects_disconnected_mesh() -> None:
    """Single unit cube certifies; disconnected 2-component cube mesh is rejected."""
    v1, f1 = _make_unit_cube((0.0, 0.0, 0.0))
    rep_single = verify_topological_manifold(v1, f1, check_self_intersections=True)
    assert rep_single.is_watertight is True
    assert rep_single.num_components == 1
    assert rep_single.is_single_component is True
    assert rep_single.num_non_manifold_vertices == 0
    assert rep_single.is_certified_solid is True

    # Two disjoint watertight cubes (separated by 3 units along X)
    v2, f2 = _make_unit_cube((3.0, 0.0, 0.0))
    verts_2c = np.vstack([v1, v2])
    faces_2c = np.vstack([f1, f2 + len(v1)])
    rep_two = verify_topological_manifold(verts_2c, faces_2c, check_self_intersections=True)
    assert rep_two.is_watertight is True
    assert rep_two.num_components == 2
    assert rep_two.is_single_component is False
    assert rep_two.is_certified_solid is False

    # Verify runner_neus_and_dust3r.check_mesh_watertight propagates single-component rejection
    _, info = check_mesh_watertight(verts_2c, faces_2c)
    assert info["num_components"] == 2
    assert info["is_certified_solid"] is False


def test_closure_rejects_pinch_vertex_non_manifold_mesh() -> None:
    """Two watertight cubes joined at one shared pinch vertex must fail certification."""
    v1, f1 = _make_unit_cube((0.0, 0.0, 0.0))
    # Vertex 6 of cube 1 is (1, 1, 1); cube 2 starts at (1, 1, 1) and shares that vertex index
    v2, f2 = _make_unit_cube((1.0, 1.0, 1.0))
    v2_rest = v2[1:]
    remap = {0: 6}
    for old_idx in range(1, len(v2)):
        remap[old_idx] = len(v1) + (old_idx - 1)
    f2_remapped = np.vectorize(remap.get)(f2)

    verts_pinch = np.vstack([v1, v2_rest])
    faces_pinch = np.vstack([f1, f2_remapped])

    rep_pinch = verify_topological_manifold(verts_pinch, faces_pinch, check_self_intersections=False)
    assert rep_pinch.num_non_manifold_vertices >= 1
    assert rep_pinch.has_pinch_vertices is True
    assert rep_pinch.is_vertex_manifold is False
    assert rep_pinch.is_certified_solid is False


# =============================================================================
# 4. Mode B1 VLM Density Plausibility Bounds & Fail-Fast Offline Guard
# =============================================================================


def test_mode_b1_vlm_density_plausibility_bounds_extreme_hallucinations() -> None:
    """Extreme hallucinated densities preserve raw mean, flag violation, and inflate sigma."""
    assert TRACK_B_TABLE_DECOUPLED is True
    assert "steel" in MATERIAL_DENSITY_PLAUSIBILITY_BOUNDS_KG_M3
    steel_lo, steel_hi = MATERIAL_DENSITY_PLAUSIBILITY_BOUNDS_KG_M3["steel"]

    # Extreme under-hallucination for steel (50 kg/m^3 << 6500 kg/m^3)
    obs_low = [
        VLMObservation(
            part_id=0,
            view_id=f"v{i}",
            material_class="steel",
            density_kg_m3=50.0,
            confidence=0.9,
        )
        for i in range(3)
    ]
    fused_low = fuse_part_observations(obs_low)
    assert math.isclose(fused_low.density_mean_kg_m3, 50.0, rel_tol=1e-6)
    assert fused_low.plausibility_violation is True
    assert fused_low.plausibility_penalty_std_kg_m3 > 0.0
    assert fused_low.sigma_vlm_kg_m3 >= fused_low.plausibility_penalty_std_kg_m3
    assert fused_low.density_mean_kg_m3 < steel_lo  # never silently clamped to Track B table

    # Extreme over-hallucination for steel (50000 kg/m^3 >> 9200 kg/m^3)
    obs_high = [
        VLMObservation(
            part_id=0,
            view_id=f"v{i}",
            material_class="steel",
            density_kg_m3=50000.0,
            confidence=0.9,
        )
        for i in range(3)
    ]
    fused_high = fuse_part_observations(obs_high)
    assert math.isclose(fused_high.density_mean_kg_m3, 50000.0, rel_tol=1e-6)
    assert fused_high.plausibility_violation is True
    assert fused_high.plausibility_penalty_std_kg_m3 > 0.0
    assert fused_high.density_mean_kg_m3 > steel_hi

    # Plausible steel observation (7850 kg/m^3): no violation, respects 5% epistemic floor
    obs_ok = [
        VLMObservation(
            part_id=0,
            view_id=f"v{i}",
            material_class="steel",
            density_kg_m3=7850.0,
            confidence=0.9,
        )
        for i in range(3)
    ]
    fused_ok = fuse_part_observations(obs_ok)
    assert fused_ok.plausibility_violation is False
    assert fused_ok.plausibility_penalty_std_kg_m3 == 0.0
    assert fused_ok.sigma_vlm_kg_m3 >= 0.05 * 7850.0 - 1e-6


def test_mode_b1_vlm_estimator_rejects_dry_run_false_with_offline_client() -> None:
    """Pairing dry_run=False with OfflineDeterministicVLMClient must fail fast."""
    with pytest.raises(ValueError):
        ModeB1VLMEstimator(
            mask_extractor=OfflineDeterministicMaskExtractor(),
            vlm_client=OfflineDeterministicVLMClient(seed=42),
            dry_run=False,
        )


# =============================================================================
# 5. Strict Fail-Fast Error on dry_run=False When GPU Deps Are Missing
# =============================================================================


def test_runner_neus_and_dust3r_strict_error_on_dry_run_false_without_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """NeuS-facto and DUSt3R/MASt3R must raise RuntimeError when dry_run=False without GPU/torch."""
    monkeypatch.setattr(runner_neus_and_dust3r, "_HAS_TORCH", False)

    with pytest.raises(RuntimeError):
        resolve_device("cuda", strict=True)

    scene = SceneInput(
        scene_id="regression_no_gpu_scene",
        views=[],
        bbox_min=np.array([-0.1, -0.1, -0.1], dtype=np.float64),
        bbox_max=np.array([0.1, 0.1, 0.1], dtype=np.float64),
    )

    with pytest.raises(RuntimeError):
        run_neus_facto(
            scene,
            output_dir=tmp_path / "neus_out",
            dry_run=False,
            mock=False,
            device="cuda",
        )

    with pytest.raises(RuntimeError):
        run_dust3r_mast3r(
            scene,
            output_dir=tmp_path / "dust3r_out",
            dry_run=False,
            mock=False,
            device="cuda",
        )


def test_runner_2dgs_gsplat_strict_error_on_dry_run_false_without_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Runner2DGSGsplat must raise RuntimeError when dry_run=False and GPU deps are missing."""
    # Force ImportError on torch/gsplat even if executed on a GPU-equipped host
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "gsplat", None)

    cfg = Runner2DGSConfig(
        output_dir=tmp_path / "2dgs_out",
        dry_run=False,
        allow_cpu_fallback=False,
        device="cuda",
    )
    runner = Runner2DGSGsplat(cfg)
    views = [_make_minimal_view_sample("v00"), _make_minimal_view_sample("v01")]

    with pytest.raises(RuntimeError):
        runner.run(views)


# =============================================================================
# 6. Notebook nbformat 4 Schema & Zero Python Syntax Errors
# =============================================================================
