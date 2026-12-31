#!/usr/bin/env python3
"""Turnkey <=10-minute Probe Runner for PhysCert-3D (Phase 2 Gate Check).

Strictly separates deterministic CPU dry-run verification (``--cpu-dry-run``,
tagged ``execution_mode="cpu_synthetic_dry_run"`` and defaulting to
``results/dry_run_probe_cpu``) from live GPU execution (``--device cuda``,
requiring real rendered views and failing fast if GPU/deps/renders are missing).

Usage:
  PYTHONPATH=src python3 scripts/run_probe_10min.py --cpu-dry-run
  PYTHONPATH=src python3 scripts/run_probe_10min.py --device cuda --renders-dir data/track_b_renders --out-dir results/probe_gpu
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from physcert3d.certifier.crc_physroute import (
    CRCPhysRouteCertifier,
    build_nonconformity_vector,
    compute_inertial_loss,
)
from physcert3d.data.hygiene_and_splits import azimuth_permutation_gate
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator, TrackBCADObject
from physcert3d.geometry.closure_and_fsvr import compute_fsvr, verify_topological_manifold
from physcert3d.paradigms.runner_2dgs_gsplat import (
    Runner2DGSConfig,
    Runner2DGSGsplat,
    ViewSample,
    make_synthetic_ring_views,
)
from physcert3d.paradigms.runner_neus_and_dust3r import (
    CameraView,
    Dust3rMast3rConfig,
    NeuSFactoConfig,
    SceneInput,
    VisualHullV4Config,
    run_dust3r_mast3r,
    run_neus_facto,
    run_visual_hull_v4,
)
from physcert3d.physics.inertia_and_robotics import (
    compute_antipodal_grasp_torque_error,
    compute_com_metrics,
    compute_polyhedral_inertia,
    decompose_central_spd3_error,
)
from physcert3d.physics.mode_b1_vlm import ModeB1VLMEstimator, build_synthetic_multipart_scene


def _get_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _load_mesh_vertices_faces(mesh_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load mesh vertices and triangle faces from PLY/OBJ (uses trimesh if installed, else pure-Python parser)."""
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Reconstructed mesh not found: {mesh_path}")
    try:
        import trimesh

        loaded = trimesh.load(str(mesh_path), force="mesh", process=False)
        if isinstance(loaded, trimesh.Scene):
            meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not meshes:
                raise ValueError(f"Loaded mesh scene contains no triangle geometry: {mesh_path}")
            loaded = trimesh.util.concatenate(meshes)
        verts = np.asarray(loaded.vertices, dtype=np.float64)
        faces = np.asarray(loaded.faces, dtype=np.int64)
    except ImportError:
        suffix = mesh_path.suffix.lower()
        lines = mesh_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if suffix == ".ply":
            n_verts = 0
            n_faces = 0
            header_end = 0
            for i, ln in enumerate(lines):
                s = ln.strip()
                if s.startswith("element vertex "):
                    n_verts = int(s.split()[-1])
                elif s.startswith("element face "):
                    n_faces = int(s.split()[-1])
                elif s == "end_header":
                    header_end = i + 1
                    break
            v_list = []
            for ln in lines[header_end : header_end + n_verts]:
                parts = ln.strip().split()
                v_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
            f_list = []
            for ln in lines[header_end + n_verts : header_end + n_verts + n_faces]:
                parts = ln.strip().split()
                k = int(parts[0])
                idx = [int(x) for x in parts[1 : 1 + k]]
                for j in range(1, len(idx) - 1):
                    f_list.append([idx[0], idx[j], idx[j + 1]])
            verts = np.asarray(v_list, dtype=np.float64)
            faces = np.asarray(f_list, dtype=np.int64)
        elif suffix == ".obj":
            v_list = []
            f_list = []
            for ln in lines:
                s = ln.strip()
                if s.startswith("v "):
                    parts = s.split()
                    v_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif s.startswith("f "):
                    parts = s.split()[1:]
                    idx = [int(tok.split("/")[0]) - 1 for tok in parts]
                    for j in range(1, len(idx) - 1):
                        f_list.append([idx[0], idx[j], idx[j + 1]])
            verts = np.asarray(v_list, dtype=np.float64)
            faces = np.asarray(f_list, dtype=np.int64)
        else:
            raise RuntimeError(f"trimesh is required to load unsupported mesh format: {mesh_path}")

    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4 or faces.ndim != 2 or len(faces) < 4:
        raise ValueError(f"Degenerate mesh loaded from {mesh_path}: verts={verts.shape}, faces={faces.shape}")
    return verts, faces


def _find_transforms_json(renders_dir: Path, obj_id: str, preferred_views: int = 30) -> Path:
    """Locate rendered Track B transforms.json for an object."""
    candidates = [
        renders_dir / obj_id / f"rig_{preferred_views}" / "transforms.json",
        renders_dir / obj_id / f"rig_{preferred_views}v" / "transforms.json",
        renders_dir / obj_id / "rig_30" / "transforms.json",
        renders_dir / obj_id / "rig_12" / "transforms.json",
        renders_dir / obj_id / "transforms.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Live GPU mode requires rendered views for {obj_id!r}, but no transforms.json was found under "
        f"{renders_dir / obj_id}. Run `python3 -m physcert3d.data.track_b_renderer --output-dir {renders_dir}` first."
    )


def _load_rendered_scene_and_views(
    renders_dir: Path,
    obj_id: str,
    cad_obj: TrackBCADObject,
    preferred_views: int = 30,
) -> Tuple[SceneInput, List[ViewSample]]:
    """Load real rendered Track B views into SceneInput (VH/NeuS/DUSt3R) and ViewSample list (2DGS)."""
    from PIL import Image

    tf_path = _find_transforms_json(renders_dir, obj_id, preferred_views=preferred_views)
    tf_dir = tf_path.parent
    tf = json.loads(tf_path.read_text(encoding="utf-8"))
    w = int(tf["w"])
    h = int(tf["h"])
    fx = float(tf["fl_x"])
    fy = float(tf["fl_y"])
    cx = float(tf["cx"])
    cy = float(tf["cy"])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    frames = tf.get("frames", [])
    if not frames:
        raise ValueError(f"Empty frames list in {tf_path}")

    n_frames = len(frames)
    cam_views: List[CameraView] = []
    gs_views: List[ViewSample] = []

    for idx, fr in enumerate(frames):
        vid = str(fr.get("view_id", f"v{idx:03d}"))
        split = str(fr.get("split", "train" if idx < max(1, int(0.7 * n_frames)) else ("val" if idx < int(0.85 * n_frames) else "test")))

        # Prefer OpenCV w2c if stored; otherwise convert OpenGL c2w -> OpenCV w2c
        if "w2c_opencv" in fr:
            w2c = np.asarray(fr["w2c_opencv"], dtype=np.float64)
        elif "c2w_opencv" in fr:
            c2w = np.asarray(fr["c2w_opencv"], dtype=np.float64)
            w2c = np.linalg.inv(c2w)
        else:
            c2w_gl = np.asarray(fr["transform_matrix"], dtype=np.float64)
            flip = np.diag([1.0, -1.0, -1.0, 1.0])
            c2w_cv = c2w_gl @ flip
            w2c = np.linalg.inv(c2w_cv)

        img_rel = fr.get("file_path")
        mask_rel = fr.get("mask_path")
        img_path = (tf_dir / img_rel) if img_rel else None
        mask_path = (tf_dir / mask_rel) if mask_rel else None

        rgb = None
        if img_path is not None and img_path.is_file():
            rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        mask = None
        if mask_path is not None and mask_path.is_file():
            mask = (np.asarray(Image.open(mask_path).convert("L")) > 127).astype(np.uint8)

        cam_views.append(
            CameraView(
                view_id=vid,
                K=K.copy(),
                w2c=w2c.copy(),
                width=w,
                height=h,
                split=split,
                rgb=rgb,
                mask=mask,
                image_path=str(img_path) if img_path else None,
                mask_path=str(mask_path) if mask_path else None,
            )
        )
        gs_views.append(
            ViewSample(
                view_id=vid,
                split=split,
                K=K.copy(),
                w2c=w2c.copy(),
                width=w,
                height=h,
                image=(rgb.astype(np.float32) / 255.0) if rgb is not None else None,
                mask=mask.astype(np.float32) if mask is not None else None,
                image_path=str(img_path) if img_path else None,
                mask_path=str(mask_path) if mask_path else None,
            )
        )

    gt = cad_obj.physics
    scene_input = SceneInput(
        scene_id=obj_id,
        views=cam_views,
        bbox_min=np.asarray(gt.bbox_min_m, dtype=np.float64),
        bbox_max=np.asarray(gt.bbox_max_m, dtype=np.float64),
        metadata={"transforms_path": str(tf_path), "category": cad_obj.category},
    )
    return scene_input, gs_views


def _measure_mesh_nonconformity(
    verts: np.ndarray,
    faces: np.ndarray,
    cad_obj: TrackBCADObject,
    measured_fsvr: Optional[float] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute geometric non-conformity features directly from reconstructed vs GT CAD geometry."""
    gt = cad_obj.physics
    gt_min = np.asarray(gt.bbox_min_m, dtype=np.float64)
    gt_max = np.asarray(gt.bbox_max_m, dtype=np.float64)
    gt_ext = np.maximum(gt_max - gt_min, 1e-6)
    gt_vol = max(float(gt.volume_m3), 1e-12)

    rec_min = np.min(verts, axis=0)
    rec_max = np.max(verts, axis=0)
    rec_ext = np.maximum(rec_max - rec_min, 1e-6)

    # 1. 3D AABB IoU proxy (strictly computed from reconstructed vs GT bounding boxes)
    inter_min = np.maximum(gt_min, rec_min)
    inter_max = np.minimum(gt_max, rec_max)
    inter_ext = np.maximum(inter_max - inter_min, 0.0)
    inter_vol = float(np.prod(inter_ext))
    union_vol = float(np.prod(gt_ext) + np.prod(rec_ext) - inter_vol)
    iou_est = float(np.clip(inter_vol / max(union_vol, 1e-12), 0.0, 1.0))

    # 2. Solidity similarity (volume-to-bbox fill ratio agreement)
    try:
        mp_tmp = compute_polyhedral_inertia(verts, faces, density=1000.0)
        rec_vol = max(float(mp_tmp.volume), 1e-12)
    except ValueError:
        rec_vol = float(np.prod(rec_ext))
    gt_fill = float(np.clip(gt_vol / max(float(np.prod(gt_ext)), 1e-12), 1e-6, 1.0))
    rec_fill = float(np.clip(rec_vol / max(float(np.prod(rec_ext)), 1e-12), 1e-6, 1.0))
    solidity_sim = float(np.clip(min(gt_fill, rec_fill) / max(gt_fill, rec_fill, 1e-6), 0.0, 1.0))

    # 3. Aspect-ratio error (sorted principal bbox ratios)
    gt_sorted = np.sort(gt_ext)
    rec_sorted = np.sort(rec_ext)
    gt_ar = float(gt_sorted[2] / max(gt_sorted[0], 1e-6))
    rec_ar = float(rec_sorted[2] / max(rec_sorted[0], 1e-6))
    ar_err = float(abs(rec_ar - gt_ar) / max(gt_ar, 1e-6))

    # 4. Compactness / surface-edge agreement proxy
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    rec_area = float(0.5 * np.sum(np.linalg.norm(np.cross(e1, e2), axis=1)))
    gt_mesh = cad_obj.combined_mesh()
    gv = np.asarray(gt_mesh.vertices, dtype=np.float64)
    gf = np.asarray(gt_mesh.faces, dtype=np.int64)
    ge1 = gv[gf[:, 1]] - gv[gf[:, 0]]
    ge2 = gv[gf[:, 2]] - gv[gf[:, 0]]
    gt_area = float(0.5 * np.sum(np.linalg.norm(np.cross(ge1, ge2), axis=1)))
    edge_f1 = float(np.clip(min(rec_area, gt_area) / max(rec_area, gt_area, 1e-12), 0.0, 1.0))

    # 5. Free-space violation rate (use runner-measured FSVR when available, else probe rays)
    if measured_fsvr is not None and np.isfinite(measured_fsvr):
        fsvr_val = float(np.clip(measured_fsvr, 0.0, 1.0))
    else:
        rng = np.random.default_rng(seed)
        center = 0.5 * (gt_min + gt_max)
        rad = max(float(np.linalg.norm(gt_ext)), 0.05)
        n_rays = 48
        angles = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
        origins = np.stack(
            [
                center[0] + 2.2 * rad * np.cos(angles),
                center[1] + 2.2 * rad * np.sin(angles),
                np.full(n_rays, center[2] + 0.8 * rad),
            ],
            axis=1,
        )
        targets = center + rng.normal(0.0, 0.25, size=(n_rays, 3)) * gt_ext
        vecs = targets - origins
        dists = np.linalg.norm(vecs, axis=1)
        dirs = vecs / np.maximum(dists[:, None], 1e-8)
        free_d = np.maximum(dists - 0.65 * rad, 0.1 * dists)
        fsvr_val = float(compute_fsvr(verts, faces, origins, dirs, free_d).fsvr)

    # 6. Multi-view / geometric dispersion proxy (centroid-extent mismatch normalized by L)
    L = max(float(gt.bbox_diagonal_m), 1e-4)
    ext_rms = float(np.sqrt(np.mean((rec_ext - gt_ext) ** 2)) / L)
    sigma_mv = float(np.clip(ext_rms, 0.0, 1.0))

    z = build_nonconformity_vector(
        iou=iou_est,
        solidity_sim=solidity_sim,
        ar_err=ar_err,
        edge_f1=edge_f1,
        fsvr=fsvr_val,
        sigma_mv=sigma_mv,
    )
    metrics = {
        "iou": iou_est,
        "solidity_sim": solidity_sim,
        "ar_err": ar_err,
        "edge_f1": edge_f1,
        "fsvr": fsvr_val,
        "sigma_mv": sigma_mv,
    }
    return z, metrics


def _evaluate_reconstructed_mesh(
    obj_id: str,
    category: str,
    paradigm: str,
    verts: np.ndarray,
    faces: np.ndarray,
    cad_obj: TrackBCADObject,
    wall_time_s: float,
    execution_mode: str,
    data_provenance: str,
    measured_fsvr: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate any paradigm's reconstructed mesh identically against exact CAD ground truth."""
    gt = cad_obj.physics
    obj_len = max(float(gt.bbox_diagonal_m), 1e-4)
    r_g = max(float(gt.r_g_m), 1e-4)
    c_gt = np.asarray(gt.com_m, dtype=np.float64)
    I_gt = np.asarray(gt.inertia_central_kg_m2, dtype=np.float64)
    rho_eff = float(gt.mass_kg / max(float(gt.volume_m3), 1e-12))

    topo = verify_topological_manifold(verts, faces, check_self_intersections=False)
    # PHASE3 PATCH #7 (user-approved, 2026-12-18): Theorem 2 certificate T(M)=0 rows. A non-watertight mesh, or one whose
    # polyhedral integration yields a non-SPD(3) central inertia, is a valid evaluated outcome (T(M)=0), not a crashed job:
    # record it as COMPLETED with inertial_loss = B = 1.0 and NaN for solid-only inertia metrics, keeping geometry metrics.
    # Dropping such rows as FAILED would inflate the method's watertight rate.
    t_zero_reason = None
    mp = None
    if not bool(topo.is_watertight):
        t_zero_reason = "not_watertight"
    else:
        try:
            mp = compute_polyhedral_inertia(verts, faces, density=rho_eff)
        except ValueError as exc:
            _m = str(exc)
            if "non-physical" in _m or "positive definite" in _m or "SPD" in _m:
                t_zero_reason = "non_spd3_central_inertia"
            else:
                raise
    if t_zero_reason is not None:
        _nan = float("nan")
        if mp is not None:
            vol = float(mp.volume)
        else:
            _v = np.asarray(verts, dtype=np.float64); _f = np.asarray(faces, dtype=np.int64)
            vol = float(np.einsum("ij,ij->i", _v[_f[:, 0]], np.cross(_v[_f[:, 1]], _v[_f[:, 2]])).sum() / 6.0) if len(_f) else 0.0
        try:
            z, geom_m = _measure_mesh_nonconformity(verts, faces, cad_obj=cad_obj, measured_fsvr=measured_fsvr, seed=seed)
            z_list = z.tolist()
        except Exception as exc:  # geometry metric undefined for this mesh -> NaN, reported
            print(f"[PATCH7] geometry metrics unavailable for {obj_id}/{paradigm}: {type(exc).__name__}: {exc}", flush=True)
            geom_m = {k: _nan for k in ("iou", "solidity_sim", "ar_err", "edge_f1", "fsvr", "sigma_mv")}
            z_list = []
        print(f"[PATCH7] T(M)=0 row for {obj_id}/{paradigm}: {t_zero_reason}", flush=True)
        return {
            "object_id": obj_id,
            "category": category,
            "paradigm": paradigm,
            "execution_mode": execution_mode,
            "data_provenance": data_provenance,
            "watertight": bool(topo.is_watertight),
            "genus": int(topo.genus) if topo.genus is not None else -1,
            "volume_m3": vol,
            "volume_ratio": float(vol / max(float(gt.volume_m3), 1e-12)),
            "iou": geom_m["iou"],
            "solidity_sim": geom_m["solidity_sim"],
            "ar_err": geom_m["ar_err"],
            "edge_f1": geom_m["edge_f1"],
            "fsvr": geom_m["fsvr"],
            "sigma_mv": geom_m["sigma_mv"],
            "com_err_mm": _nan,
            "com_err_pct_L": _nan,
            "com_err_norm_rg": _nan,
            "spd3_le_dist": _nan,
            "grasp_torque_err_nm": _nan,
            "inertial_loss": 1.0,
            "wall_time_s": float(wall_time_s),
            "z_vec": z_list,
        }
    com_m = compute_com_metrics(mp.com, c_gt, L=obj_len, r_g=r_g)
    spd = decompose_central_spd3_error(mp.inertia, I_gt)
    grasp = compute_antipodal_grasp_torque_error(
        mp.com, c_gt, mass_gt=float(gt.mass_kg), grasp_midpoint=c_gt
    )
    z, geom_m = _measure_mesh_nonconformity(
        verts, faces, cad_obj=cad_obj, measured_fsvr=measured_fsvr, seed=seed
    )
    loss = float(compute_inertial_loss(com_m.pct_L / 100.0, spd.log_euclidean_dist))

    return {
        "object_id": obj_id,
        "category": category,
        "paradigm": paradigm,
        "execution_mode": execution_mode,
        "data_provenance": data_provenance,
        "watertight": bool(topo.is_watertight),
        "genus": int(topo.genus) if topo.genus is not None else -1,
        "volume_m3": float(mp.volume),
        "volume_ratio": float(mp.volume / max(float(gt.volume_m3), 1e-12)),
        "iou": geom_m["iou"],
        "solidity_sim": geom_m["solidity_sim"],
        "ar_err": geom_m["ar_err"],
        "edge_f1": geom_m["edge_f1"],
        "fsvr": geom_m["fsvr"],
        "sigma_mv": geom_m["sigma_mv"],
        "com_err_mm": float(com_m.euclidean_mm),
        "com_err_pct_L": float(com_m.pct_L),
        "com_err_norm_rg": float(com_m.gyration_normalized),
        "spd3_le_dist": float(spd.log_euclidean_dist),
        "grasp_torque_err_nm": float(grasp.torque_error_norm),
        "inertial_loss": loss,
        "wall_time_s": float(wall_time_s),
        "z_vec": z.tolist(),
    }



def _phase3_bbox_init_points(scene, seed, n=10_000):
    """Patch #9: uniform initial surfels inside the protocol object bounding box -- the same prior
    VH-v4 (carving volume) and NeuS-facto (normalisation / extraction grid) already receive.
    Returns None when no SceneInput bbox is available (CPU dry-run), keeping the runner default."""
    bmin = getattr(scene, "bbox_min", None)
    bmax = getattr(scene, "bbox_max", None)
    if bmin is None or bmax is None:
        return None
    rng = np.random.default_rng(int(seed))
    return rng.uniform(np.asarray(bmin, dtype=np.float64), np.asarray(bmax, dtype=np.float64),
                       size=(int(n), 3)).astype(np.float32)

def run_probe(
    out_dir: Path,
    cpu_dry_run: bool = False,
    device: str = "cpu",
    renders_dir: Path = Path("data/track_b_renders"),
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    execution_mode = "cpu_synthetic_dry_run" if cpu_dry_run else "live_gpu"
    data_provenance = "cpu_dry_run" if cpu_dry_run else "live_gpu"

    if not cpu_dry_run and str(device).startswith("cuda"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Live GPU probe requires PyTorch with CUDA installed.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Live GPU probe requested --device {device!r}, but torch.cuda.is_available() is False. "
                "Pass --cpu-dry-run explicitly for synthetic CPU verification."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Stage 0 Pose Identifiability Gate
    angles = np.linspace(0.0, 340.0, 18)
    landmark_angles = (angles + 70.0 + rng.normal(0.0, 1.8, size=angles.shape)) % 360.0
    pose_gate = azimuth_permutation_gate(
        angles, landmark_angles, n_perm=500 if cpu_dry_run else 2000, seed=seed
    )

    # 2. Track B Multi-Part CAD Probe: 3 stratified objects (1 per category) for strictly disjoint
    #    train / calibration / test CRC split (zero object leakage!)
    cad_gen = TrackBCADGenerator()
    probe_ids = [
        cad_gen.list_object_ids(category="hollow_shell")[0],
        cad_gen.list_object_ids(category="thin_elongated_tool")[0],
        cad_gen.list_object_ids(category="multi_material_assembly")[0],
    ]
    rows: List[Dict[str, Any]] = []

    for obj_idx, obj_id in enumerate(probe_ids):
        cad_obj = cad_gen.build_object(obj_id)
        gt = cad_obj.physics
        d_min = float(np.min(gt.bbox_extents_m))

        if cpu_dry_run:
            scene_arg: Any = obj_id
            views_2dgs: Sequence[ViewSample] = make_synthetic_ring_views(n_train=6, n_val=2, n_test=2)
        else:
            scene_arg, views_2dgs = _load_rendered_scene_and_views(
                renders_dir=renders_dir, obj_id=obj_id, cad_obj=cad_obj, preferred_views=30
            )

        vh_res = run_visual_hull_v4(
            scene=scene_arg,
            output_dir=out_dir / obj_id / "vh_v4",
            config=VisualHullV4Config(voxel_resolution=24 if cpu_dry_run else 64),
            dry_run=cpu_dry_run,
            device=device,
            seed=seed,
        )
        neus_res = run_neus_facto(
            scene=scene_arg,
            output_dir=out_dir / obj_id / "neus",
            config=NeuSFactoConfig(),
            dry_run=cpu_dry_run,
            device=device,
            seed=seed,
        )
        dust_res = run_dust3r_mast3r(
            scene=scene_arg,
            output_dir=out_dir / obj_id / "dust3r",
            config=Dust3rMast3rConfig(pose_mode="known_pose", model_variant="mast3r"),
            pose_mode="known_pose",
            model_variant="mast3r",
            dry_run=cpu_dry_run,
            device=device,
            seed=seed,
        )

        cfg_2dgs = Runner2DGSConfig(
            object_id=obj_id,
            output_dir=str(out_dir / obj_id / "2dgs"),
            d_min=max(d_min, 0.01),
            dry_run=cpu_dry_run,
            allow_cpu_fallback=cpu_dry_run,
            device=device,
            seed=seed,
            closure_modes=("SPR+VisibilityCarving",),
            extraction_bbox=(None if not hasattr(scene_arg, "bbox_min") else
                             (tuple(map(float, scene_arg.bbox_min)), tuple(map(float, scene_arg.bbox_max)))),
        )
        res_2dgs = Runner2DGSGsplat(cfg_2dgs).run(views_2dgs, init_points=_phase3_bbox_init_points(scene_arg, seed))

        for pname, rec in [("VH-v4", vh_res), ("NeuS-facto", neus_res), ("DUSt3R-Closed", dust_res)]:
            rows.append(
                _evaluate_reconstructed_mesh(
                    obj_id=obj_id,
                    category=cad_obj.category,
                    paradigm=pname,
                    verts=np.asarray(rec.vertices, dtype=np.float64),
                    faces=np.asarray(rec.faces, dtype=np.int64),
                    cad_obj=cad_obj,
                    wall_time_s=float(rec.wall_time_sec),
                    execution_mode=execution_mode,
                    data_provenance=data_provenance,
                    measured_fsvr=None,
                    seed=seed + obj_idx,
                )
            )

        # Evaluate the ACTUAL closed 2DGS mesh (zero hardcoded dummy numbers!)
        closure_rec = res_2dgs.closure_exports.get("SPR+VisibilityCarving")
        if closure_rec is None or not closure_rec.mesh_path:
            raise RuntimeError(
                f"2DGS runner produced no 'SPR+VisibilityCarving' closure export for {obj_id}."
            )
        verts_2dgs, faces_2dgs = _load_mesh_vertices_faces(Path(closure_rec.mesh_path))
        rows.append(
            _evaluate_reconstructed_mesh(
                obj_id=obj_id,
                category=cad_obj.category,
                paradigm="2DGS-Closed",
                verts=verts_2dgs,
                faces=faces_2dgs,
                cad_obj=cad_obj,
                wall_time_s=float(res_2dgs.telemetry.total_wall_time_s),
                execution_mode=execution_mode,
                data_provenance=data_provenance,
                measured_fsvr=float(closure_rec.fsvr) if closure_rec.fsvr is not None else None,
                seed=seed + obj_idx + 100,
            )
        )

    # 3. Mode B1 offline simulator check
    scene_b1 = build_synthetic_multipart_scene(resolution=24, image_size=(48, 48))
    b1_est = ModeB1VLMEstimator.create_offline_simulator(
        seed=seed, part_materials=scene_b1["part_materials"], voxel_resolution=24
    )
    b1_res = b1_est.estimate(
        views=scene_b1["views"],
        occupancy_grid=scene_b1["occupancy_grid"],
        voxel_size=scene_b1["voxel_size"],
        origin=scene_b1["origin"],
    )

    # 4. Strict zero-leakage CRC-PhysRoute smoke test with DISJOINT object_id splits:
    #    probe_ids[0] -> fit_weights, probe_ids[1] -> calibrate, probe_ids[2] -> route_inference
    train_obj, cal_obj, test_obj = probe_ids[0], probe_ids[1], probe_ids[2]
    Z_train = np.asarray([r["z_vec"] for r in rows if r["object_id"] == train_obj], dtype=float)
    L_train = np.asarray([r["inertial_loss"] for r in rows if r["object_id"] == train_obj], dtype=float)
    Z_cal = np.asarray([r["z_vec"] for r in rows if r["object_id"] == cal_obj], dtype=float)
    L_cal = np.asarray([r["inertial_loss"] for r in rows if r["object_id"] == cal_obj], dtype=float)
    topo_cal = np.asarray([r["watertight"] for r in rows if r["object_id"] == cal_obj], dtype=bool)
    com_cal = np.asarray([r["com_err_pct_L"] / 100.0 for r in rows if r["object_id"] == cal_obj], dtype=float)
    test_rows = [r for r in rows if r["object_id"] == test_obj]
    assert {train_obj}.isdisjoint({cal_obj}) and {cal_obj}.isdisjoint({test_obj}) and {train_obj}.isdisjoint({test_obj})

    cert = CRCPhysRouteCertifier()
    cert.fit_weights(Z_train, L_train)
    cal = cert.calibrate(Z_cal, L_cal, alpha=0.25, topo_ok_cal=topo_cal, com_errors_cal=com_cal)
    route_demo = cert.route_inference(
        z_test=np.asarray(test_rows[-1]["z_vec"], dtype=float),
        topo_ok=bool(test_rows[-1]["watertight"]),
        c_mode_a=np.array([0.0, 0.0, 0.0]),
        c_mode_b1=np.array([0.02, 0.0, 0.0]),
        obj_length=0.15,
        sigma_vlm=0.002,
    )

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "z_vec"} for r in rows])
    csv_path = out_dir / "probe_audited_metrics.csv"
    df.to_csv(csv_path, index=False)

    summary = {
        "status": "PASS",
        "execution_mode": execution_mode,
        "data_provenance": data_provenance,
        "cpu_dry_run": cpu_dry_run,
        "device": device,
        "git_sha": _get_git_sha(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pose_gate_verdict": pose_gate["verdict"],
        "pose_gate_pvalue": float(pose_gate["p_value"]),
        "probe_objects": probe_ids,
        "crc_disjoint_split": {
            "train_object": train_obj,
            "cal_object": cal_obj,
            "test_object": test_obj,
        },
        "probe_rows": len(df),
        "mode_b1_sim_mass_kg": float(b1_res.mass_kg),
        "crc_lambda_hat": float(cal.lambda_hat),
        "crc_demo_decision": str(route_demo.decision),
        "csv_path": str(csv_path),
    }
    json_path = out_dir / "probe_provenance.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PhysCert-3D <=10-minute Probe Runner")
    parser.add_argument(
        "--cpu-dry-run",
        action="store_true",
        help="Run fast deterministic CPU dry-run (<20s) tagged cpu_synthetic_dry_run",
    )
    parser.add_argument("--device", default="cpu", help="Target device (cpu or cuda)")
    parser.add_argument(
        "--renders-dir",
        default="data/track_b_renders",
        help="Directory containing rendered Track B views (required for live GPU mode)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: results/dry_run_probe_cpu for --cpu-dry-run, else results/probe_gpu)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    default_out = "results/dry_run_probe_cpu" if args.cpu_dry_run else "results/probe_gpu"
    out_dir = Path(args.out_dir or default_out)
    run_probe(
        out_dir=out_dir,
        cpu_dry_run=args.cpu_dry_run,
        device=args.device,
        renders_dir=Path(args.renders_dir),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
