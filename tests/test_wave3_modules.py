"""Extended Pytest QA Suite for Wave 3 PhysCert-3D (CRC-PhysRoute) Modules.

Covers:
  1. Track A FYDP-20 real-data adapter (both audited CSVs, exact 20 targets,
     16/20 accepted vs. 4/20 rejected, exact 1D balance-jig CoM errors,
     SHA-256 duplicate provenance, and CRC-PhysRoute bundle masking).
  2. Track B CPU software renderer (deterministic camera poses, OpenCV/OpenGL
     transforms, finite RGB/depth outputs with zero NaNs, silhouette mask
     projection sanity).
  3. ABO-500 bridge (ADE/ALDE/APE/MnRE + [0.01, 100.0] kg clipping, SOTA
     baseline consistency for NeRF2Physics ALDE 0.771 & Gen2Physics ALDE 0.651,
     zero-leakage split + Gate 5/CRC wrapper certification, RQ4/SC4 decoupling).
  4. Ablations A1-A6 CLI smoke test (`--cpu-verify` JSON schema + pose_gate_verdict).
  5. Theorem 1 sharp minimax bound numerical verification across
     kappa in [1.5, 20] and eta in [0, 0.3], plus finite-epsilon 3D convergence
     from `scripts/plot_paper02_figures.py`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from physcert3d.certifier.crc_physroute import CRCPhysRouteCertifier, RouteDecision
from physcert3d.data.fydp20_adapter import (
    BALANCE_JIG_OBJECTS,
    DEFAULT_NEUS_V6_CSV_PATH,
    DEFAULT_V4_CSV_PATH,
    load_and_merge_fydp20,
    run_real_data_audit_summary,
    to_crc_physroute_bundle,
)
from physcert3d.data.hygiene_and_splits import stratified_view_split
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator, make_box
from physcert3d.data.track_b_renderer import (
    RenderConfig,
    SoftwareTriangleRasterizer,
    opencv_c2w_to_opengl_c2w,
    opengl_c2w_to_opencv_c2w,
    resolve_rig_intrinsics,
)
from physcert3d.paradigms.abo500_bridge import (
    SUPPORTED_SOTA_METHODS,
    ExternalSOTAOutput,
    PhysCertSOTAWrapper,
    check_abo500_vs_inertia_correlation,
    compute_abo500_metrics,
    normalize_sota_method_name,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(script_name: str):
    """Dynamically load a script under scripts/ without mutating sys.path permanently."""
    script_path = SCRIPTS_DIR / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_calibrated_certifier(seed: int = 42) -> CRCPhysRouteCertifier:
    """Fit and calibrate a small deterministic CRCPhysRouteCertifier on disjoint splits."""
    rng = np.random.default_rng(seed)
    n_train, n_cal = 80, 120
    z_all = rng.uniform(0.0, 0.45, size=(n_train + n_cal, 6))
    weights = np.array([0.45, 0.25, 0.20, 0.30, 0.65, 0.35])
    losses = np.clip(z_all @ weights + rng.normal(0.0, 0.02, size=n_train + n_cal), 0.0, 1.0)
    com_errs = np.clip(0.02 + 0.15 * z_all[:, 0], 0.0, 0.2)

    cert = CRCPhysRouteCertifier()
    cert.fit_weights(z_all[:n_train], losses[:n_train])
    cert.calibrate(
        z_all[n_train:],
        losses[n_train:],
        alpha=0.15,
        com_errors_cal=com_errs[n_train:],
    )
    return cert


# =============================================================================
# 1. FYDP-20 Real Data Adapter Tests
# =============================================================================


def test_fydp20_loads_both_real_csvs_and_verifies_20_targets() -> None:
    assert DEFAULT_V4_CSV_PATH.is_file(), f"Missing v4 CSV: {DEFAULT_V4_CSV_PATH}"
    assert DEFAULT_NEUS_V6_CSV_PATH.is_file(), f"Missing NeuS v6 CSV: {DEFAULT_NEUS_V6_CSV_PATH}"

    merged = load_and_merge_fydp20(DEFAULT_V4_CSV_PATH, DEFAULT_NEUS_V6_CSV_PATH, strict=True)
    assert len(merged) == 20
    assert merged["target_id"].nunique() == 20
    assert merged["object"].nunique() == 10
    assert set(merged["lens"].unique()) == {"1x", "2x"}

    # Every independent physical object must have exact paired (1x, 2x) captures
    lens_per_obj = merged.groupby("object")["lens"].apply(lambda s: tuple(sorted(s)))
    assert (lens_per_obj == ("1x", "2x")).all()


def test_fydp20_neus_v6_16_accepted_and_4_exact_rejected() -> None:
    merged = load_and_merge_fydp20(strict=True)
    summary = run_real_data_audit_summary(merged)
    v6 = summary["neus_v6_4gate_audit"]

    assert v6["accepted_count"] == 16
    assert v6["rejected_count"] == 4
    assert math.isclose(v6["accept_rate_pct"], 80.0, abs_tol=1e-6)
    assert math.isclose(v6["reject_rate_pct"], 20.0, abs_tol=1e-6)

    rejected_ids = {item["target_id"] for item in v6["rejected_targets"]}
    assert rejected_ids == {"cup_2x", "pen_2x", "brush_1x", "gripper_2x"}

    # Verify exact agreement between CSV verdict and recomputed 4-gate threshold checks
    assert bool((merged["neus_v6_accepted"] == merged["neus_v6_all_4_gates_pass"]).all())


def test_fydp20_balance_jig_exact_com_errors() -> None:
    merged = load_and_merge_fydp20(strict=True)
    summary = run_real_data_audit_summary(merged)
    bal = summary["balance_jig_com_audit"]

    assert bal["n_objects_measured"] == 3
    assert bal["n_targets_measured"] == 6
    assert frozenset(bal["measured_objects"]) == BALANCE_JIG_OBJECTS

    by_tid = {row["target_id"]: row["com_abs_error_uniform_cm"] for row in bal["per_target"]}
    assert math.isclose(by_tid["highlighter_1x"], 0.038, abs_tol=1e-6)
    assert math.isclose(by_tid["pen_1x"], 0.537, abs_tol=1e-6)
    assert math.isclose(by_tid["scissor_1x"], 1.415, abs_tol=1e-6)
    assert math.isclose(bal["com_abs_error_uniform_cm"]["min"], 0.038, abs_tol=1e-6)
    assert math.isclose(bal["com_abs_error_uniform_cm"]["max"], 1.415, abs_tol=1e-6)


def test_fydp20_sha256_provenance_and_crc_bundle() -> None:
    merged = load_and_merge_fydp20(strict=True)
    summary = run_real_data_audit_summary(merged)
    sha = summary["sha256_duplicate_audit"]

    assert sha["total_photos_inspected"] == 646
    assert sha["total_valid_unique_photos"] == 520
    assert sha["total_exact_sha256_duplicates"] == 126
    assert sha["targets_with_duplicates_count"] == 1
    assert sha["targets_with_duplicates"][0]["target_id"] == "pen_2x"
    assert sha["targets_with_duplicates"][0]["exact_sha256_duplicates"] == 126
    assert math.isclose(sha["targets_with_duplicates"][0]["duplicate_rate_pct"], 50.0, abs_tol=1e-6)

    # Strict provenance accounting on all 20 rows
    assert bool(
        (merged["photos_inspected"] == merged["valid_unique_photos"] + merged["exact_sha256_duplicates"]).all()
    )

    bundle = to_crc_physroute_bundle(merged, iou_source="neus_v6")
    assert bundle.n_targets == 20
    assert bundle.n_objects == 10
    assert len(bundle.object_clustered_df) == 10
    assert bundle.z_matrix_6d.shape == (20, 6)
    assert bundle.z_matrix_4d_measured.shape == (20, 4)
    assert np.all(np.isfinite(bundle.z_matrix_6d))
    # First 4 features are measured; FSVR & sigma_mv are unmeasured in CSVs (strictly masked False)
    assert bool(bundle.measured_feature_mask[:, :4].all())
    assert not bool(bundle.measured_feature_mask[:, 4:].any())
    assert np.all(bundle.z_matrix_6d[:, 4:] == 0.0)


# =============================================================================
# 2. Track B CPU Renderer Tests
# =============================================================================


def test_track_b_renderer_deterministic_camera_poses_and_transforms(tmp_path: Path) -> None:
    gen = TrackBCADGenerator()
    oid = gen.list_object_ids()[0]
    obj_a = gen.build_object(oid)
    obj_b = gen.build_object(oid)

    # Deterministic 12-view camera poses across repeated builds
    assert len(obj_a.camera_rig_12.poses) == 12
    for pa, pb in zip(obj_a.camera_rig_12.poses, obj_b.camera_rig_12.poses):
        assert pa.view_id == pb.view_id
        assert np.allclose(pa.c2w, pb.c2w, atol=1e-12)
        assert np.allclose(pa.w2c, pb.w2c, atol=1e-12)
        # OpenCV <-> OpenGL roundtrip identity
        c2w_gl = opencv_c2w_to_opengl_c2w(pa.c2w)
        c2w_rt = opengl_c2w_to_opencv_c2w(c2w_gl)
        assert np.allclose(c2w_rt, pa.c2w, atol=1e-12)

    # Render tiny 48x48 rig to disk and verify transforms.json schema
    cfg = RenderConfig(image_width=48, image_height=48, save_depth_npy=True, save_depth_png=True)
    renderer = SoftwareTriangleRasterizer(config=cfg)
    views, summary = renderer.render_rig(obj_a, rig=12, output_dir=tmp_path / "rig12")
    assert len(views) == 12
    assert summary is not None and summary.transforms_path.is_file()

    tf_data = json.loads(summary.transforms_path.read_text(encoding="utf-8"))
    assert tf_data["object_id"] == oid
    assert tf_data["num_views"] == 12
    assert tf_data["w"] == 48 and tf_data["h"] == 48
    assert len(tf_data["frames"]) == 12


def test_track_b_renderer_cpu_finite_rgb_depth_zero_nans() -> None:
    gen = TrackBCADGenerator()
    obj = gen.build_object(gen.list_object_ids()[0])
    cfg = RenderConfig(image_width=64, image_height=64)
    renderer = SoftwareTriangleRasterizer(config=cfg)

    views_1, _ = renderer.render_rig(obj, rig=12, output_dir=None)
    views_2, _ = renderer.render_rig(obj, rig=12, output_dir=None)

    assert len(views_1) == 12
    for v1, v2 in zip(views_1, views_2):
        assert v1.rgb.shape == (64, 64, 3) and v1.rgb.dtype == np.uint8
        assert v1.depth_m.shape == (64, 64) and v1.depth_m.dtype == np.float32
        assert v1.mask.shape == (64, 64) and v1.mask.dtype == np.uint8
        # Zero NaNs / Infs everywhere
        assert np.all(np.isfinite(v1.rgb))
        assert np.all(np.isfinite(v1.depth_m))
        assert np.all(v1.depth_m >= 0.0)
        # Pixel-exact determinism across runs
        assert np.array_equal(v1.rgb, v2.rgb)
        assert np.array_equal(v1.depth_m, v2.depth_m)
        assert np.array_equal(v1.mask, v2.mask)


def test_track_b_renderer_silhouette_mask_projection_sanity() -> None:
    gen = TrackBCADGenerator()
    obj = gen.build_object(gen.list_object_ids()[0])
    cfg = RenderConfig(image_width=96, image_height=96)
    renderer = SoftwareTriangleRasterizer(config=cfg)
    views, _ = renderer.render_rig(obj, rig=12, output_dir=None)

    w, h, K = resolve_rig_intrinsics(obj.camera_rig_12, image_width=96, image_height=96)
    verts = obj.combined_mesh().vertices

    for pose, rv in zip(obj.camera_rig_12.poses[:4], views[:4]):
        # Binary mask {0, 255} and exact foreground alignment with depth > 0
        unique_mask_vals = set(np.unique(rv.mask).tolist())
        assert unique_mask_vals.issubset({0, 255})
        assert 0.01 < rv.mask_coverage < 0.95
        fg_mask = rv.mask == 255
        fg_depth = rv.depth_m > 0.0
        assert np.array_equal(fg_mask, fg_depth)
        assert 0.0 < rv.depth_min_m <= rv.depth_max_m

        # Project 3D mesh vertices via K @ w2c and confirm tight 2D bbox agreement with mask
        w2c = np.asarray(pose.w2c, dtype=np.float64)
        v_cam = verts @ w2c[:3, :3].T + w2c[:3, 3]
        assert np.all(v_cam[:, 2] > 0.0)
        u_proj = K[0, 0] * (v_cam[:, 0] / v_cam[:, 2]) + K[0, 2]
        v_proj = K[1, 1] * (v_cam[:, 1] / v_cam[:, 2]) + K[1, 2]

        ys, xs = np.nonzero(fg_mask)
        assert xs.min() >= math.floor(float(u_proj.min())) - 2
        assert xs.max() <= math.ceil(float(u_proj.max())) + 2
        assert ys.min() >= math.floor(float(v_proj.min())) - 2
        assert ys.max() <= math.ceil(float(v_proj.max())) + 2
        assert abs(xs.mean() - float(np.clip(u_proj, 0, w - 1).mean())) < 10.0
        assert abs(ys.mean() - float(np.clip(v_proj, 0, h - 1).mean())) < 10.0


# =============================================================================
# 3. ABO-500 Bridge Tests
# =============================================================================


def test_abo500_metric_computation_ade_alde_ape_mnre_and_clipping() -> None:
    # Exact identity check
    m_true = np.array([0.5, 2.0, 10.0])
    exact = compute_abo500_metrics(m_true, m_true)
    assert math.isclose(exact.ade_kg, 0.0, abs_tol=1e-12)
    assert math.isclose(exact.alde, 0.0, abs_tol=1e-12)
    assert math.isclose(exact.ape_pct, 0.0, abs_tol=1e-12)
    assert math.isclose(exact.mnre, 1.0, abs_tol=1e-12)
    assert exact.n_clipped_low == 0 and exact.n_clipped_high == 0

    # Hand-verified calculation including [0.01, 100.0] kg clipping
    # Raw predictions: [0.001 -> 0.01, 2.0 -> 2.0, 250.0 -> 100.0]
    m_pred_raw = np.array([0.001, 2.0, 250.0])
    m_gt = np.array([0.1, 1.0, 50.0])
    res = compute_abo500_metrics(m_pred_raw, m_gt)

    assert res.n_clipped_low == 1
    assert res.n_clipped_high == 1
    assert np.allclose(res.m_pred_clipped_kg, [0.01, 2.0, 100.0])

    exp_ade = np.mean([abs(0.01 - 0.1), abs(2.0 - 1.0), abs(100.0 - 50.0)])
    exp_alde = np.mean([abs(math.log(0.01 / 0.1)), abs(math.log(2.0)), abs(math.log(2.0))])
    exp_ape = np.mean([90.0, 100.0, 100.0])
    exp_mnre = np.mean([0.1, 0.5, 0.5])

    assert math.isclose(res.ade_kg, exp_ade, rel_tol=1e-9)
    assert math.isclose(res.alde, exp_alde, rel_tol=1e-9)
    assert math.isclose(res.ape_pct, exp_ape, rel_tol=1e-9)
    assert math.isclose(res.mnre, exp_mnre, rel_tol=1e-9)


def test_abo500_sota_baseline_table_consistency() -> None:
    # Verify supported SOTA registry and alias normalization
    assert set(SUPPORTED_SOTA_METHODS) == {
        "NeRF2Physics",
        "PhysGS",
        "GaussianProperty",
        "Gen2Physics",
    }
    assert normalize_sota_method_name("nerf2physics") == "NeRF2Physics"
    assert normalize_sota_method_name("gen_2_physics") == "Gen2Physics"
    with pytest.raises(ValueError):
        normalize_sota_method_name("UnknownMethod")

    # Published ABO-500 SOTA ALDE baselines: NeRF2Physics = 0.771, Gen2Physics = 0.651
    # Verify metric-identity consistency: for constant log-ratio |ln(m_hat/m_true)| = ALDE,
    # compute_abo500_metrics must reproduce exact ALDE and MnRE = exp(-ALDE).
    rng = np.random.default_rng(7)
    m_gt = rng.uniform(0.2, 15.0, size=50)
    signs = rng.choice([-1.0, 1.0], size=50)

    nerf2phys_alde_ref = 0.771
    gen2phys_alde_ref = 0.651

    m_nerf2phys = m_gt * np.exp(signs * nerf2phys_alde_ref)
    m_gen2phys = m_gt * np.exp(signs * gen2phys_alde_ref)

    met_n2p = compute_abo500_metrics(m_nerf2phys, m_gt)
    met_g2p = compute_abo500_metrics(m_gen2phys, m_gt)

    assert math.isclose(met_n2p.alde, nerf2phys_alde_ref, rel_tol=1e-9)
    assert math.isclose(met_g2p.alde, gen2phys_alde_ref, rel_tol=1e-9)
    assert math.isclose(met_n2p.mnre, math.exp(-nerf2phys_alde_ref), rel_tol=1e-9)
    assert math.isclose(met_g2p.mnre, math.exp(-gen2phys_alde_ref), rel_tol=1e-9)
    # Gen2Physics improves over NeRF2Physics on both ALDE (lower) and MnRE (higher)
    assert met_g2p.alde < met_n2p.alde
    assert met_g2p.mnre > met_n2p.mnre


def test_abo500_zero_leakage_split_and_wrapper_certification() -> None:
    # Verify zero-leakage view split has strictly disjoint train/val/test sets
    df_views = pd.DataFrame({
        "view_id": [f"v{i:02d}" for i in range(36)],
        "elevation_deg": [15.0] * 12 + [45.0] * 12 + [75.0] * 12,
        "azimuth_deg": list(np.linspace(0.0, 330.0, 12)) * 3,
    })
    splits = stratified_view_split(df_views, train_frac=0.6, val_frac=0.2, seed=42)
    tr_ids = set(splits["train"]["view_id"])
    va_ids = set(splits["val"]["view_id"])
    te_ids = set(splits["test"]["view_id"])
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)
    assert len(tr_ids) + len(va_ids) + len(te_ids) == 36

    # Wrap watertight box (certified) vs open/broken mesh (rejected by Gate 5)
    cert = _make_calibrated_certifier(seed=42)
    wrapper = PhysCertSOTAWrapper(cert, max_fsvr_gate=0.10, check_self_intersections=False)

    box = make_box((0.12, 0.08, 0.06), center=(0.0, 0.0, 0.03))
    good_out = ExternalSOTAOutput(
        method_name="Gen2Physics",
        object_id="box_closed",
        vertices=box.vertices,
        faces=box.faces,
        uniform_density_kg_m3=1200.0,
        predicted_mass_kg=0.70,
        geom_metrics={"iou": 0.96, "solidity_sim": 0.99, "ar_err": 0.01, "edge_f1": 0.95, "fsvr": 0.01, "sigma_mv": 0.005},
        gt_mass_kg=0.6912,
        gt_com=np.array([0.0, 0.0, 0.03]),
    )
    open_out = ExternalSOTAOutput(
        method_name="NeRF2Physics",
        object_id="box_open",
        vertices=box.vertices,
        faces=box.faces[:-2],  # remove two triangles -> non-watertight
        uniform_density_kg_m3=1200.0,
        predicted_mass_kg=0.70,
        geom_metrics={"iou": 0.96, "solidity_sim": 0.99, "ar_err": 0.01, "edge_f1": 0.95, "fsvr": 0.01, "sigma_mv": 0.005},
        gt_mass_kg=0.6912,
    )

    results, df_batch = wrapper.wrap_batch([good_out, open_out])
    assert len(results) == 2 and len(df_batch) == 2
    assert results[0].gate5_passed is True
    assert results[0].certified is True
    assert results[1].gate5_passed is False
    assert results[1].decision == RouteDecision.REJECT_REPAIR
    assert results[1].certified is False

    summary = wrapper.summarize_benchmark(df_batch, n_boot=500)
    assert summary["n_total"] == 2
    assert math.isclose(summary["gate5_pass_rate"], 0.5, abs_tol=1e-9)
    assert "abo500_metrics" in summary


def test_abo500_rq4_decoupling_correlation_check() -> None:
    rng = np.random.default_rng(123)
    n = 60
    # Independent low-APE scalar masses with high 3D CoM and SPD(3) errors
    mass_ape = rng.uniform(1.0, 14.0, size=n)
    com_err_pct_L = rng.uniform(1.0, 18.0, size=n)
    spd3_le = rng.uniform(0.05, 0.90, size=n)

    report = check_abo500_vs_inertia_correlation(
        mass_ape_pct=mass_ape,
        com_error=com_err_pct_L,
        spd3_inertia_error=spd3_le,
        equivalence_thresh=0.50,
        n_boot=1000,
        alpha=0.05,
        seed=42,
    )
    assert report.n_objects == n
    assert report.sc4_com_passed is True
    assert report.sc4_spd3_passed is True
    assert report.sc4_joint_passed is True
    assert report.com_abs_rho_upper_bound < 0.50
    assert report.spd3_abs_rho_upper_bound < 0.50
    assert report.n_low_mass_ape == n
    assert report.decoupled_com_failure_rate > 0.3
    assert report.decoupled_spd3_failure_rate > 0.3


# =============================================================================
# 4. Ablations A1-A6 CLI Smoke Test
# =============================================================================


def test_ablations_a1_to_a6_cpu_verify_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "ablations_cpu_verify"
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_ablations_a1_to_a6.py"),
        "--cpu-verify",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert proc.returncode == 0

    summary_path = out_dir / "ablations_a1_to_a6_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["status"] == "PASS"
    assert summary["cpu_verify"] is True
    assert summary["track_b_objects"] == 45
    assert summary["ablations_executed"] == ["A1", "A2", "A3", "A4", "A5", "A6"]
    assert summary["ablations"]["A6"]["pose_gate_verdict"] == "PASS"
    assert summary["ablations"]["A4"]["all_laws_verified"] is True
    assert summary["ablations"]["A6"]["n_targets"] == 20
    assert summary["ablations"]["A6"]["n_independent_objects"] == 10

    expected_csvs = [
        "a1_conformal_feature_ablation.csv",
        "a2_closure_inertial_drift.csv",
        "a3_view_sparsity_curve.csv",
        "a4_sim3_scale_perturbation.csv",
        "a5_router_comparison.csv",
        "a6_fydp20_hygiene_audit.csv",
        "multiplicity_holm_bh_fdr_table.csv",
    ]
    for fname in expected_csvs:
        fpath = out_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0


# =============================================================================
# 5. Theorem 1 Sharp Bound Numerical Verification
# =============================================================================


def test_theorem1_sharp_bound_across_kappa_and_eta() -> None:
    """Verify Theorem 1 exact equality for the 2-point extremal distribution across
    kappa in [1.5, 20] and eta in [0, 0.3].
    """
    kappas = np.linspace(1.5, 20.0, 16)
    etas = np.linspace(0.0, 0.3, 7)
    D_v = 1.0  # diameter of 1D visual hull V = [0, 1]

    for kappa in kappas:
        p_star = 1.0 / (math.sqrt(kappa) + 1.0)
        density_bound = ((math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)) * D_v

        # (a) Pure density 2-point extremal distribution at x=0 (weight 1-p*, rho=1)
        #     and x=D_v (weight p*, rho=kappa) achieves exact Theorem 1(b) equality
        c_unif_omega = p_star * D_v
        c_het_omega = (kappa * p_star * D_v) / (kappa * p_star + (1.0 - p_star))
        density_shift = abs(c_het_omega - c_unif_omega)
        assert math.isclose(density_shift, density_bound, rel_tol=1e-12, abs_tol=1e-12)

        # Verify p* strictly maximizes the 2-point density shift over p in (0, 1)
        for p_alt in (0.1, 0.25, 0.5, 0.75, 0.9):
            c_u = p_alt * D_v
            c_h = (kappa * p_alt * D_v) / (kappa * p_alt + (1.0 - p_alt))
            assert abs(c_h - c_u) <= density_bound + 1e-12

        # (b) Combined (kappa, eta) verification across eta in [0, 0.3]:
        # Place cavity C of volume fraction eta at x=0 and solid Omega of volume fraction
        # (1 - eta) split into 2-point extremal poles at x=0 (fraction (1-p*) of Omega, rho=1)
        # and x=D_v (fraction p* of Omega, rho=kappa).
        for eta in etas:
            # Visual hull V has total volume 1:
            #   mass at x=0: eta (cavity) + (1 - eta)*(1 - p*) (low-density pole)
            #   mass at x=D_v: (1 - eta)*p* (high-density pole)
            c_v_hom = (1.0 - eta) * p_star * D_v
            r_v = max(c_v_hom, D_v - c_v_hom)  # max_{x in V} |x - c_V|

            # Homogeneous solid Omega centroid & heterogeneous solid Omega CoM
            c_omega_hom = p_star * D_v
            c_omega_het = (kappa * p_star * D_v) / (kappa * p_star + (1.0 - p_star))

            cavity_shift = abs(c_v_hom - c_omega_hom)
            cavity_bound = (eta / (1.0 - eta)) * r_v
            assert cavity_shift <= cavity_bound + 1e-12

            # Full Theorem 1 inequality holds for every (kappa, eta)
            total_shift = abs(c_v_hom - c_omega_het)
            thm1_rhs = cavity_bound + density_bound
            assert total_shift <= thm1_rhs + 1e-12

            # Pure boundary-concentrated cavity at the farthest pole achieves exact
            # Theorem 1(a) equality: |c(V, rho_bar) - c(Omega, rho_bar)| == (eta/(1-eta)) * R_V
            # Place cavity of volume eta at x=D_v and solid Omega of volume (1-eta) at x=0:
            c_v_cav = eta * D_v
            r_v_cav = max(c_v_cav, D_v - c_v_cav)  # = (1 - eta) * D_v since eta <= 0.3 < 0.5
            c_omega_cav = 0.0
            exact_cav_shift = abs(c_v_cav - c_omega_cav)
            assert math.isclose(exact_cav_shift, (eta / (1.0 - eta)) * r_v_cav, rel_tol=1e-12, abs_tol=1e-12)


def test_plot_paper02_figures_theorem1_finite_eps_convergence() -> None:
    """Verify the 3D finite-epsilon dumbbell and cavity constructions in
    scripts/plot_paper02_figures.py converge tightly to Theorem 1's sharp bounds.
    """
    mod = _load_script_module("plot_paper02_figures.py")
    eps = 1e-3

    for kappa in (1.5, 4.0, 10.0, 20.0):
        expected = (math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)
        got = mod._numerical_dumbbell_density_shift(kappa, eps=eps)
        assert got <= expected + 1e-9
        assert math.isclose(got, expected, rel_tol=1e-2)

    for eta in (0.0, 0.1, 0.2, 0.3):
        expected = eta / (1.0 - eta)
        got = mod._numerical_cavity_shell_shift(eta, eps=eps)
        assert got <= expected + 1e-9
        assert math.isclose(got, expected, rel_tol=1e-2, abs_tol=1e-4)
