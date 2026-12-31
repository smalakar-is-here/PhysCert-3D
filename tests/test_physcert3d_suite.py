"""Comprehensive Verification & QA Test Suite for PhysCert-3D (Phase 2).

Verifies:
  1. Exact Mirtich polyhedral inertia against analytic solid box + Sim(3) s^3/s^5/s^2 laws.
  2. Central SPD(3) inertia decomposition + static tipping-margin & antipodal grasp-torque proxies.
  3. Theorem 1 (Sharp Minimax Silhouette-Equivalence CoM Indeterminacy Bound) validity & sharpness.
  4. Theorem 2 (Split-Conformal Risk Control) empirical selective risk <= alpha & CRC-PhysRoute router.
  5. FSVR detection of hallucinated Screened Poisson cap over an open cavity vs. 0.0 on true floor.
  6. Stage 0 SHA-256 deduplication, zero-leakage stratified split, and azimuth permutation gate.
  7. Track B 45-object multi-part CAD generator + statistical rigor engine (Mann-Whitney, Wilcoxon, Holm/BH).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from physcert3d.certifier.crc_physroute import CRCPhysRouteCertifier
from physcert3d.data.hygiene_and_splits import (
    azimuth_permutation_gate,
    deduplicate_by_sha256,
    stratified_view_split,
)
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator, make_box
from physcert3d.geometry.closure_and_fsvr import compute_fsvr
from physcert3d.physics.inertia_and_robotics import (
    apply_sim3_scale_perturbation,
    compute_antipodal_grasp_torque_error,
    compute_polyhedral_inertia,
    compute_static_tipping_margin_error,
    decompose_central_spd3_error,
)
from physcert3d.stats.rigorous_eval import (
    apply_multiplicity_control,
    mann_whitney_and_stratified_perm,
    paired_wilcoxon_contrast,
)


def test_mirtich_solid_box_and_sim3_scaling() -> None:
    lx, ly, lz = 0.20, 0.10, 0.05
    rho = 2700.0
    box = make_box((lx, ly, lz), center=(0.03, -0.02, 0.01))
    mp = compute_polyhedral_inertia(box.vertices, box.faces, density=rho)

    v_true = lx * ly * lz
    m_true = rho * v_true
    ixx_true = (1.0 / 12.0) * m_true * (ly**2 + lz**2)
    iyy_true = (1.0 / 12.0) * m_true * (lx**2 + lz**2)
    izz_true = (1.0 / 12.0) * m_true * (lx**2 + ly**2)

    assert math.isclose(mp.volume, v_true, rel_tol=1e-4)
    assert math.isclose(mp.mass, m_true, rel_tol=1e-4)
    assert np.allclose(mp.com, [0.03, -0.02, 0.01], atol=1e-5)
    assert np.allclose(np.diag(mp.inertia), [ixx_true, iyy_true, izz_true], rtol=1e-4)

    # Verify exact Sim(3) s^3, s^5, s^2 laws
    s = 1.15
    pert = apply_sim3_scale_perturbation(mp.volume, mp.mass, mp.com, mp.inertia, s=s)
    assert pert.laws_verified is True
    assert math.isclose(pert.V_scaled, (s**3) * mp.volume, rel_tol=1e-6)
    assert np.allclose(pert.I_scaled, (s**5) * mp.inertia, rtol=1e-6)
    assert math.isclose(pert.s2_rg_sq_ratio, s**2, rel_tol=1e-6)


def test_central_spd3_and_robotics_proxies() -> None:
    I_gt = np.diag([0.002, 0.004, 0.008])
    I_hat = np.diag([0.0022, 0.0041, 0.0079])
    spd = decompose_central_spd3_error(I_hat, I_gt, eig_sep_thresh=1.15)
    assert 0.0 < spd.log_euclidean_dist < 0.2

    poly = np.array([[-0.05, -0.05], [0.05, -0.05], [0.05, 0.05], [-0.05, 0.05]])
    tip = compute_static_tipping_margin_error(np.array([0.01, 0.0, 0.05]), np.array([0.0, 0.0, 0.05]), poly)
    assert math.isclose(tip.abs_margin_error, 0.01, abs_tol=1e-6)

    grasp = compute_antipodal_grasp_torque_error(
        np.array([0.01, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), mass_gt=0.5, grasp_midpoint=np.zeros(3)
    )
    assert grasp.torque_error_norm > 0.0


def test_theorem1_minimax_bound_and_sharpness() -> None:
    for kappa in (2.0, 5.0, 10.0, 20.0):
        D = 1.0
        p_star = 1.0 / (math.sqrt(kappa) + 1.0)
        c_unif = p_star * D
        c_het = (kappa * p_star * D) / (kappa * p_star + (1.0 - p_star))
        shift = abs(c_het - c_unif)
        bound = ((math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)) * D
        assert shift <= bound + 1e-12
        assert math.isclose(shift, bound, rel_tol=1e-6)


def test_theorem2_conformal_risk_control_and_router() -> None:
    rng = np.random.default_rng(42)
    n_train, n_cal, n_test = 60, 120, 200
    Z_all = rng.uniform(0.0, 0.5, size=(n_train + n_cal + n_test, 6))
    true_w = np.array([0.5, 0.3, 0.2, 0.4, 0.6, 0.3])
    losses_all = np.clip(Z_all @ true_w + rng.normal(0.0, 0.03, size=len(Z_all)), 0.0, 1.0)

    cert = CRCPhysRouteCertifier()
    cert.fit_weights(Z_all[:n_train], losses_all[:n_train])
    alpha = 0.15
    cal = cert.calibrate(Z_all[n_train : n_train + n_cal], losses_all[n_train : n_train + n_cal], alpha=alpha)

    scores_test = cert.score(Z_all[n_train + n_cal :])
    emp_risk = float(np.mean(losses_all[n_train + n_cal :] * (scores_test <= cal.lambda_hat)))
    assert emp_risk <= alpha + 0.05

    rej = cert.route_inference(
        z_test=Z_all[0],
        topo_ok=False,
        c_mode_a=np.zeros(3),
        c_mode_b1=np.array([0.02, 0.0, 0.0]),
        obj_length=0.1,
        sigma_vlm=0.001,
    )
    assert "REJECT" in str(rej.decision).upper()


def test_fsvr_catches_hallucinated_cap_over_cavity() -> None:
    cap_verts = np.array([
        [-0.04, -0.04, 0.08],
        [0.04, -0.04, 0.08],
        [0.04, 0.04, 0.08],
        [-0.04, 0.04, 0.08],
    ])
    cap_faces = np.array([[0, 1, 2], [0, 2, 3]])
    rays_o = np.array([[0.0, 0.0, 0.20], [0.01, -0.01, 0.20], [-0.01, 0.01, 0.20]])
    rays_d = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    free_depth = np.array([0.18, 0.18, 0.18])

    res_cap = compute_fsvr(cap_verts, cap_faces, rays_o, rays_d, free_depth)
    assert res_cap.fsvr > 0.5

    floor_verts = cap_verts.copy()
    floor_verts[:, 2] = 0.01
    res_floor = compute_fsvr(floor_verts, cap_faces, rays_o, rays_d, free_depth)
    assert res_floor.fsvr == 0.0


def test_stage0_dedup_split_and_permutation_gate(tmp_path: Path) -> None:
    f1 = tmp_path / "a.bin"
    f2 = tmp_path / "b.bin"
    f3 = tmp_path / "c.bin"
    f1.write_bytes(b"identical-photo")
    f2.write_bytes(b"identical-photo")
    f3.write_bytes(b"unique-photo")

    unique, dup_map, audit = deduplicate_by_sha256([f1, f2, f3])
    assert len(unique) == 2
    assert audit["duplicate_files"] == 1

    df = pd.DataFrame({
        "view_id": [f"v{i}" for i in range(30)],
        "elevation_deg": [0.0] * 10 + [30.0] * 10 + [60.0] * 10,
        "azimuth_deg": list(np.linspace(0, 324, 10)) * 3,
    })
    splits = stratified_view_split(df, train_frac=0.6, val_frac=0.2, seed=42)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 30

    angles = np.linspace(0.0, 340.0, 18)
    landmarks = (angles + 95.0) % 360.0
    gate = azimuth_permutation_gate(angles, landmarks, n_perm=500, alpha=0.01, seed=42)
    assert gate["verdict"] == "PASS"
    assert gate["p_value"] < 0.01


def test_track_b_45_objects_and_stats() -> None:
    gen = TrackBCADGenerator()
    ids = gen.list_object_ids()
    assert len(ids) == 45

    obj0 = gen.build_object(ids[0])
    assert obj0.physics.volume_m3 > 0.0
    assert obj0.physics.mass_kg > 0.0
    assert obj0.physics.is_spd3 is True

    acc = np.array([0.01, 0.015, 0.012, 0.018, 0.011, 0.014])
    rej = np.array([0.08, 0.11, 0.09, 0.12, 0.10, 0.15])
    mw = mann_whitney_and_stratified_perm(acc, rej, n_perm=1000, seed=42, alternative="less")
    assert mw["mwu_p"] < 0.01

    wx = paired_wilcoxon_contrast(acc, rej, alternative="less")
    assert wx["p_value"] < 0.05

    mc = apply_multiplicity_control({"H1": 0.002, "H2": 0.015}, {"A1": 0.01, "A2": 0.20})
    assert mc["confirmatory"]["rejected"]["H1"] is True
