#!/usr/bin/env python3
"""Resumable Full Dual-Track H200 / Kaggle Sweep Orchestrator for PhysCert-3D.

Orchestrates:
  - Track A: FYDP-20 real multi-lens turntable (10 objects x 2 lenses, frozen Track B CRC thresholds)
  - Track B: 45-object Multi-Part CAD suite (30-view + 12-view sparse, nested 5-fold object CV)
  - Track C: Synthetic O1-O8 analytic Theorem 1 tightness & Sim(3) scaling verification
  - Ablations A1-A6 + Holm-Bonferroni / BH-FDR statistical summary export

Supports atomic checkpoint persistence (``PENDING`` / ``RUNNING`` / ``COMPLETED`` / ``FAILED``),
``--resume``, ``--max-jobs``, ``--time-budget-min``, and ``--shard-index`` / ``--num-shards``
for multi-session Kaggle T4x2 or single-node NVIDIA H200 execution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
from physcert3d.paradigms.runner_2dgs_gsplat import (
    Runner2DGSConfig,
    Runner2DGSGsplat,
    ViewSample,
    make_synthetic_ring_views,
)
from physcert3d.paradigms.runner_neus_and_dust3r import (
    Dust3rMast3rConfig,
    NeuSFactoConfig,
    VisualHullV4Config,
    run_dust3r_mast3r,
    run_neus_facto,
    run_visual_hull_v4,
)
from physcert3d.physics.inertia_and_robotics import apply_sim3_scale_perturbation

VALID_STATUSES = frozenset({"PENDING", "RUNNING", "COMPLETED", "FAILED"})

# Track C analytic O1-O8 benchmark configurations: (id, description, kappa, eta, scale_s)
TRACK_C_CONFIGS: Sequence[tuple[str, str, float, float, float]] = (
    ("O1_Homogeneous_Solid", "Pure homogeneous baseline", 1.0, 0.0, 1.05),
    ("O2_Hollow_Shell_LowEta", "Shallow cavity shell", 1.0, 0.10, 0.95),
    ("O3_Hollow_Shell_HighEta", "Deep boundary cavity", 1.0, 0.30, 1.10),
    ("O4_Bimaterial_LowKappa", "Low density contrast", 2.0, 0.0, 0.90),
    ("O5_Bimaterial_MedKappa", "Medium density contrast", 5.0, 0.0, 1.20),
    ("O6_Bimaterial_HighKappa", "Extreme steel/foam contrast", 20.0, 0.0, 0.80),
    ("O7_Joint_Cavity_Density_Mod", "Combined moderate cavity + density", 4.0, 0.15, 1.10),
    ("O8_Joint_Cavity_Density_Ext", "Combined extreme cavity + density", 15.0, 0.25, 0.85),
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _append_row_csv(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_row = pd.DataFrame([row])
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    df_row.to_csv(csv_path, mode="a", header=write_header, index=False)


def _sync_cad_dir_metadata(
    cad_dir: Path,
    cad_gen: TrackBCADGenerator,
) -> Dict[str, Any]:
    """Ensure ``cad_dir`` exists and export/cache Track B CAD suite metadata there."""
    resolved_cad_dir = cad_dir.resolve()
    resolved_cad_dir.mkdir(parents=True, exist_ok=True)
    cache_path = resolved_cad_dir / "track_b_cad_metadata.json"

    specs_payload: List[Dict[str, Any]] = []
    for oid in cad_gen.list_object_ids():
        spec = cad_gen.get_spec(oid)
        specs_payload.append(
            {
                "object_id": str(spec.object_id),
                "name": str(spec.name),
                "category": str(spec.category),
                "description": str(spec.description),
            }
        )
    metadata = {
        "schema_version": getattr(cad_gen, "SCHEMA_VERSION", "1.0"),
        "cad_dir": str(resolved_cad_dir),
        "num_objects": len(specs_payload),
        "cached_unix": time.time(),
        "objects": specs_payload,
    }
    _atomic_write_json(cache_path, metadata)
    return {
        "cad_dir": str(resolved_cad_dir),
        "metadata_cache_path": str(cache_path),
        "num_objects": len(specs_payload),
    }


def build_sweep_manifest(
    out_dir: Path,
    tracks: Sequence[str],
    ablations: Sequence[str],
    seeds: Sequence[int],
    device: str,
    resume: bool = False,
    cad_dir: Optional[Path] = None,
) -> dict:
    """Build or resume the checkpointable sweep manifest covering Tracks A, B, C & Ablations A1-A6."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "sweep_manifest.json"

    prior_completed: Dict[str, Dict[str, Any]] = {}
    if resume and manifest_path.is_file():
        prior_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for job in prior_data.get("jobs", []):
            if job.get("status") == "COMPLETED":
                prior_completed[str(job["job_id"])] = job

    cad_gen = TrackBCADGenerator()
    track_b_ids = cad_gen.list_object_ids()

    jobs: List[Dict[str, Any]] = []
    if "B" in tracks:
        for obj_id in track_b_ids:
            for paradigm in ("VH-v4", "NeuS-facto", "2DGS-Closed", "DUSt3R-Closed"):
                run_seeds = list(seeds) if paradigm in ("NeuS-facto", "2DGS-Closed") else [seeds[0]]
                for s in run_seeds:
                    jobs.append(
                        {
                            "job_id": f"TrackB_{obj_id}_{paradigm}_30v_s{s}",
                            "track": "B",
                            "object_id": obj_id,
                            "paradigm": paradigm,
                            "views": 30,
                            "seed": int(s),
                            "status": "PENDING",
                        }
                    )
                jobs.append(
                    {
                        "job_id": f"TrackB_{obj_id}_{paradigm}_12v_s{seeds[0]}",
                        "track": "B",
                        "object_id": obj_id,
                        "paradigm": paradigm,
                        "views": 12,
                        "seed": int(seeds[0]),
                        "status": "PENDING",
                    }
                )

    if "A" in tracks:
        fydp_objects = [
            "cup",
            "highlighter",
            "stapler",
            "pen",
            "scissor",
            "brush",
            "clip",
            "gripper",
            "spoon",
            "tester",
        ]
        for obj in fydp_objects:
            for lens in ("1x", "2x"):
                for paradigm in ("VH-v4", "NeuS-facto", "2DGS-Closed", "DUSt3R-Closed"):
                    run_seeds = list(seeds) if paradigm in ("NeuS-facto", "2DGS-Closed") else [seeds[0]]
                    for s in run_seeds:
                        jobs.append(
                            {
                                "job_id": f"TrackA_{obj}_{lens}_{paradigm}_s{s}",
                                "track": "A",
                                "object_id": f"{obj}_{lens}",
                                "paradigm": paradigm,
                                "views": -1,
                                "seed": int(s),
                                "status": "PENDING",
                            }
                        )

    if "C" in tracks:
        for cfg_id, desc, kappa, eta, scale_s in TRACK_C_CONFIGS:
            jobs.append(
                {
                    "job_id": f"TrackC_{cfg_id}",
                    "track": "C",
                    "object_id": cfg_id,
                    "paradigm": "Analytic-Theorem1-Sim3",
                    "views": 0,
                    "seed": int(seeds[0]),
                    "kappa": float(kappa),
                    "eta": float(eta),
                    "scale_s": float(scale_s),
                    "description": desc,
                    "status": "PENDING",
                }
            )

    for ab_id in ablations:
        jobs.append(
            {
                "job_id": f"Ablation_{ab_id}",
                "track": "ABLATION",
                "object_id": str(ab_id),
                "paradigm": "AblationSuite",
                "views": 0,
                "seed": int(seeds[0]),
                "status": "PENDING",
            }
        )

    # Restore previously COMPLETED jobs when resuming
    restored = 0
    if prior_completed:
        for job in jobs:
            jid = job["job_id"]
            if jid in prior_completed:
                job.update(prior_completed[jid])
                job["status"] = "COMPLETED"
                restored += 1

    cad_meta = _sync_cad_dir_metadata(cad_dir, cad_gen) if cad_dir is not None else None

    manifest: Dict[str, Any] = {
        "created_unix": time.time(),
        "device": device,
        "tracks": list(tracks),
        "ablations": list(ablations),
        "seeds": [int(s) for s in seeds],
        "cad_dir": cad_meta["cad_dir"] if cad_meta is not None else None,
        "cad_metadata_cache": cad_meta["metadata_cache_path"] if cad_meta is not None else None,
        "resumed_completed_jobs": restored,
        "total_jobs": len(jobs),
        "jobs": jobs,
    }
    if resume and manifest_path.is_file():
        prior_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(prior_data.get("combined_ablation_summary"), dict):
            manifest["combined_ablation_summary"] = prior_data["combined_ablation_summary"]
    _atomic_write_json(manifest_path, manifest)
    return manifest


def _load_view_samples_from_transforms(tf_path: Path) -> List[ViewSample]:
    """Load real multi-view camera transforms (OpenCV or OpenGL) into ViewSample objects for 2DGS."""
    from PIL import Image

    if not tf_path.is_file():
        raise FileNotFoundError(
            f"Track A 2DGS live view loader requires transforms.json at {tf_path}."
        )
    tf_dir = tf_path.parent
    tf = json.loads(tf_path.read_text(encoding="utf-8"))
    frames = tf.get("frames", [])
    if not frames:
        raise ValueError(f"Empty frames list in {tf_path}")

    # Resolve image dimensions and intrinsics (supports explicit fl_x/fl_y or camera_angle_x fallback)
    w = tf.get("w")
    h = tf.get("h")
    if w is None or h is None:
        first_rel = frames[0].get("file_path")
        if first_rel and (tf_dir / first_rel).is_file():
            with Image.open(tf_dir / first_rel) as im0:
                w, h = im0.size
        else:
            w, h = 512, 512
    w = int(w)
    h = int(h)
    if "fl_x" in tf:
        fx = float(tf["fl_x"])
        fy = float(tf.get("fl_y", fx))
    elif "camera_angle_x" in tf:
        fx = float(0.5 * w / math.tan(0.5 * float(tf["camera_angle_x"])))
        fy = fx
    else:
        fx = float(max(w, h))
        fy = fx
    cx = float(tf.get("cx", 0.5 * w))
    cy = float(tf.get("cy", 0.5 * h))
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    n_frames = len(frames)
    views: List[ViewSample] = []
    for idx, fr in enumerate(frames):
        vid = str(fr.get("view_id", f"v{idx:03d}"))
        split = str(
            fr.get(
                "split",
                "train"
                if idx < max(1, int(0.7 * n_frames))
                else ("val" if idx < int(0.85 * n_frames) else "test"),
            )
        )
        if "w2c_opencv" in fr:
            w2c = np.asarray(fr["w2c_opencv"], dtype=np.float64)
        elif "c2w_opencv" in fr:
            w2c = np.linalg.inv(np.asarray(fr["c2w_opencv"], dtype=np.float64))
        else:
            c2w_gl = np.asarray(fr["transform_matrix"], dtype=np.float64)
            flip = np.diag([1.0, -1.0, -1.0, 1.0])
            w2c = np.linalg.inv(c2w_gl @ flip)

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

        views.append(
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
    return views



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

def _execute_track_b_or_a_job(
    job: Dict[str, Any],
    out_dir: Path,
    renders_dir: Path,
    track_a_dir: Path,
    cad_gen: TrackBCADGenerator,
    device: str,
    cpu_dry_run: bool,
) -> Dict[str, Any]:
    """Dispatch a single Track B or Track A reconstruction job to its real paradigm runner."""
    from run_probe_10min import (
        _evaluate_reconstructed_mesh,
        _load_mesh_vertices_faces,
        _load_rendered_scene_and_views,
    )

    track = str(job["track"])
    obj_id = str(job["object_id"])
    paradigm = str(job["paradigm"])
    n_views = int(job.get("views", 30))
    seed = int(job.get("seed", 42))
    execution_mode = "cpu_synthetic_dry_run" if cpu_dry_run else "live_gpu"
    data_provenance = "cpu_dry_run" if cpu_dry_run else "live_gpu"

    job_dir = out_dir / "jobs" / str(job["job_id"])
    job_dir.mkdir(parents=True, exist_ok=True)

    if track == "B":
        cad_obj = cad_gen.build_object(obj_id)
        gt = cad_obj.physics
        d_min = max(float(np.min(gt.bbox_extents_m)), 0.01)

        if cpu_dry_run:
            scene_arg: Any = obj_id
            views_2dgs = make_synthetic_ring_views(n_train=6, n_val=2, n_test=2)
        else:
            scene_arg, views_2dgs = _load_rendered_scene_and_views(
                renders_dir=renders_dir,
                obj_id=obj_id,
                cad_obj=cad_obj,
                preferred_views=n_views if n_views > 0 else 30,
            )

        if paradigm == "VH-v4":
            rec = run_visual_hull_v4(
                scene=scene_arg,
                output_dir=job_dir,
                config=VisualHullV4Config(voxel_resolution=24 if cpu_dry_run else 64),
                dry_run=cpu_dry_run,
                device=device,
                seed=seed,
            )
            verts = np.asarray(rec.vertices, dtype=np.float64)
            faces = np.asarray(rec.faces, dtype=np.int64)
            wall_s = float(rec.wall_time_sec)
            fsvr_val = None
        elif paradigm == "NeuS-facto":
            rec = run_neus_facto(
                scene=scene_arg,
                output_dir=job_dir,
                config=NeuSFactoConfig(),
                dry_run=cpu_dry_run,
                device=device,
                seed=seed,
            )
            verts = np.asarray(rec.vertices, dtype=np.float64)
            faces = np.asarray(rec.faces, dtype=np.int64)
            wall_s = float(rec.wall_time_sec)
            fsvr_val = None
        elif paradigm == "DUSt3R-Closed":
            rec = run_dust3r_mast3r(
                scene=scene_arg,
                output_dir=job_dir,
                config=Dust3rMast3rConfig(pose_mode="known_pose", model_variant="mast3r"),
                pose_mode="known_pose",
                model_variant="mast3r",
                dry_run=cpu_dry_run,
                device=device,
                seed=seed,
            )
            verts = np.asarray(rec.vertices, dtype=np.float64)
            faces = np.asarray(rec.faces, dtype=np.int64)
            wall_s = float(rec.wall_time_sec)
            fsvr_val = None
        elif paradigm == "2DGS-Closed":
            cfg_2dgs = Runner2DGSConfig(
                object_id=obj_id,
                output_dir=str(job_dir),
                d_min=d_min,
                dry_run=cpu_dry_run,
                allow_cpu_fallback=cpu_dry_run,
                device=device,
                seed=seed,
                closure_modes=("SPR+VisibilityCarving",),
                extraction_bbox=(None if not hasattr(scene_arg, "bbox_min") else
                                 (tuple(map(float, scene_arg.bbox_min)), tuple(map(float, scene_arg.bbox_max)))),
            )
            res_2dgs = Runner2DGSGsplat(cfg_2dgs).run(views_2dgs, init_points=_phase3_bbox_init_points(scene_arg, seed))
            closure_rec = res_2dgs.closure_exports.get("SPR+VisibilityCarving")
            if closure_rec is None or not closure_rec.mesh_path:
                raise RuntimeError(f"2DGS produced no SPR+VisibilityCarving closure export for {obj_id}.")
            verts, faces = _load_mesh_vertices_faces(Path(closure_rec.mesh_path))
            wall_s = float(res_2dgs.telemetry.total_wall_time_s)
            fsvr_val = float(closure_rec.fsvr) if closure_rec.fsvr is not None else None
        else:
            raise ValueError(f"Unsupported paradigm: {paradigm!r}")

        row = _evaluate_reconstructed_mesh(
            obj_id=obj_id,
            category=cad_obj.category,
            paradigm=paradigm,
            verts=verts,
            faces=faces,
            cad_obj=cad_obj,
            wall_time_s=wall_s,
            execution_mode=execution_mode,
            data_provenance=data_provenance,
            measured_fsvr=fsvr_val,
            seed=seed,
        )
        row.pop("z_vec", None)
        row["job_id"] = str(job["job_id"])
        row["track"] = "B"
        row["views"] = n_views
        row["seed"] = seed
        return row

    # Track A (FYDP-20 real multi-lens capture): requires staged per-target transforms.json in live mode
    target_scene_dir = track_a_dir / obj_id
    if not cpu_dry_run and not (target_scene_dir / "transforms.json").is_file():
        raise FileNotFoundError(
            f"Track A live reconstruction for {obj_id!r} requires staged camera captures at "
            f"{target_scene_dir / 'transforms.json'}."
        )

    scene_arg_a: Any = target_scene_dir if not cpu_dry_run else obj_id
    if paradigm == "VH-v4":
        rec = run_visual_hull_v4(
            scene=scene_arg_a,
            output_dir=job_dir,
            config=VisualHullV4Config(voxel_resolution=24 if cpu_dry_run else 64),
            dry_run=cpu_dry_run,
            device=device,
            seed=seed,
        )
        watertight = bool(rec.is_watertight)
        vol_m3 = float(rec.signed_volume_m3)
        wall_s = float(rec.wall_time_sec)
        fsvr_val = float("nan")
    elif paradigm == "NeuS-facto":
        rec = run_neus_facto(
            scene=scene_arg_a,
            output_dir=job_dir,
            config=NeuSFactoConfig(),
            dry_run=cpu_dry_run,
            device=device,
            seed=seed,
        )
        watertight = bool(rec.is_watertight)
        vol_m3 = float(rec.signed_volume_m3)
        wall_s = float(rec.wall_time_sec)
        fsvr_val = float("nan")
    elif paradigm == "DUSt3R-Closed":
        rec = run_dust3r_mast3r(
            scene=scene_arg_a,
            output_dir=job_dir,
            config=Dust3rMast3rConfig(pose_mode="known_pose", model_variant="mast3r"),
            pose_mode="known_pose",
            model_variant="mast3r",
            dry_run=cpu_dry_run,
            device=device,
            seed=seed,
        )
        watertight = bool(rec.is_watertight)
        vol_m3 = float(rec.signed_volume_m3)
        wall_s = float(rec.wall_time_sec)
        fsvr_val = float("nan")
    elif paradigm == "2DGS-Closed":
        if cpu_dry_run:
            views_a = make_synthetic_ring_views(n_train=6, n_val=2, n_test=2)
        else:
            views_a = _load_view_samples_from_transforms(target_scene_dir / "transforms.json")
        cfg_2dgs = Runner2DGSConfig(
            object_id=obj_id,
            output_dir=str(job_dir),
            d_min=0.01,
            dry_run=cpu_dry_run,
            allow_cpu_fallback=cpu_dry_run,
            device=device,
            seed=seed,
            closure_modes=("SPR+VisibilityCarving",),
        )
        res_2dgs = Runner2DGSGsplat(cfg_2dgs).run(views_a)
        closure_rec = res_2dgs.closure_exports.get("SPR+VisibilityCarving")
        if closure_rec is None or not closure_rec.mesh_path:
            raise RuntimeError(f"2DGS produced no SPR+VisibilityCarving closure export for {obj_id}.")
        watertight = bool(closure_rec.is_watertight)
        vol_m3 = float("nan")
        try:
            from physcert3d.physics.inertia_and_robotics import compute_polyhedral_inertia

            verts_a, faces_a = _load_mesh_vertices_faces(Path(closure_rec.mesh_path))
            vol_m3 = float(compute_polyhedral_inertia(verts_a, faces_a, density=1000.0).volume)
        except Exception:
            vol_m3 = float("nan")
        wall_s = float(res_2dgs.telemetry.total_wall_time_s)
        fsvr_val = float(closure_rec.fsvr) if closure_rec.fsvr is not None else float("nan")
    else:
        raise ValueError(f"Unsupported paradigm: {paradigm!r}")

    return {
        "job_id": str(job["job_id"]),
        "track": "A",
        "object_id": obj_id,
        "category": "fydp20_real",
        "paradigm": paradigm,
        "views": n_views,
        "seed": seed,
        "execution_mode": execution_mode,
        "data_provenance": data_provenance,
        "watertight": watertight,
        "volume_m3": vol_m3,
        "fsvr": fsvr_val,
        "wall_time_s": wall_s,
    }


def _execute_track_c_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Execute exact analytic Theorem 1 minimax sharpness + Sim(3) scaling check for O1-O8."""
    kappa = float(job["kappa"])
    eta = float(job["eta"])
    scale_s = float(job["scale_s"])
    D_v = 1.0

    # Theorem 1(b) exact 2-point extremal density bound
    p_star = 1.0 / (math.sqrt(kappa) + 1.0)
    c_unif = p_star * D_v
    c_het = (kappa * p_star * D_v) / (kappa * p_star + (1.0 - p_star))
    density_shift = abs(c_het - c_unif)
    density_bound = ((math.sqrt(kappa) - 1.0) / (math.sqrt(kappa) + 1.0)) * D_v
    density_tightness_err = abs(density_shift - density_bound)

    # Theorem 1(a) exact boundary-concentrated cavity bound
    c_v_cav = eta * D_v
    r_v_cav = max(c_v_cav, D_v - c_v_cav)
    cavity_shift = abs(c_v_cav - 0.0)
    cavity_bound = (eta / max(1.0 - eta, 1e-12)) * r_v_cav
    cavity_tightness_err = abs(cavity_shift - cavity_bound)

    # Sim(3) exact s^3 / s^5 / s^2 scaling check
    law = apply_sim3_scale_perturbation(
        V=1.0e-3,
        m=1.2,
        c=np.array([0.02, -0.01, 0.03], dtype=np.float64),
        I=np.diag([2.5e-4, 3.1e-4, 4.0e-4]),
        s=scale_s,
    )
    return {
        "job_id": str(job["job_id"]),
        "track": "C",
        "object_id": str(job["object_id"]),
        "kappa": kappa,
        "eta": eta,
        "scale_s": scale_s,
        "density_shift": density_shift,
        "density_bound": density_bound,
        "density_tightness_err": density_tightness_err,
        "cavity_shift": cavity_shift,
        "cavity_bound": cavity_bound,
        "cavity_tightness_err": cavity_tightness_err,
        "sim3_laws_verified": bool(law.laws_verified),
        "execution_mode": "exact_analytic_cpu",
        "data_provenance": "exact_analytic",
    }


def _execute_ablation_job(
    job: Dict[str, Any],
    out_dir: Path,
    sweep_csv: Path,
    device: str,
    seeds: Sequence[int],
    cpu_dry_run: bool,
    mode_b1_csv: Optional[Path] = None,
    open_meshes_dir: Optional[Path] = None,
) -> Path:
    """Invoke scripts/run_ablations_a1_to_a6.py for a single ablation into an isolated subdirectory."""
    ab_name = str(job["object_id"])
    ab_out_dir = out_dir / ("dry_run_ablations" if cpu_dry_run else "ablations")
    single_out_dir = ab_out_dir / f"single_{ab_name}"
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_ablations_a1_to_a6.py"),
        "--ablations",
        ab_name,
        "--out-dir",
        str(single_out_dir),
        "--sweep-csv",
        str(sweep_csv),
        "--device",
        device,
        "--seeds",
        *[str(s) for s in seeds],
    ]
    if cpu_dry_run:
        cmd.append("--cpu-verify")
    if mode_b1_csv is not None:
        cmd.extend(["--mode-b1-csv", str(mode_b1_csv)])
    if open_meshes_dir is not None:
        cmd.extend(["--open-meshes-dir", str(open_meshes_dir)])
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Ablation {ab_name} exited with code {proc.returncode}")
    job["ablation_out_dir"] = str(single_out_dir)
    return single_out_dir


def _execute_combined_ablation_summary(
    ablations: Sequence[str],
    out_dir: Path,
    sweep_csv: Path,
    device: str,
    seeds: Sequence[int],
    cpu_dry_run: bool,
    mode_b1_csv: Optional[Path] = None,
    open_meshes_dir: Optional[Path] = None,
) -> Path:
    """Run the combined ablation summary & Holm-Bonferroni/BH-FDR multiplicity pass into ``ab_out_dir``."""
    ab_out_dir = out_dir / ("dry_run_ablations" if cpu_dry_run else "ablations")
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_ablations_a1_to_a6.py"),
        "--ablations",
        *[str(a) for a in ablations],
        "--out-dir",
        str(ab_out_dir),
        "--sweep-csv",
        str(sweep_csv),
        "--device",
        device,
        "--seeds",
        *[str(s) for s in seeds],
    ]
    if cpu_dry_run:
        cmd.append("--cpu-verify")
    if mode_b1_csv is not None:
        cmd.extend(["--mode-b1-csv", str(mode_b1_csv)])
    if open_meshes_dir is not None:
        cmd.extend(["--open-meshes-dir", str(open_meshes_dir)])
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Combined ablation summary pass exited with code {proc.returncode}")
    return ab_out_dir


def execute_sweep(
    manifest: Dict[str, Any],
    out_dir: Path,
    renders_dir: Path,
    track_a_dir: Path,
    device: str,
    cpu_dry_run: bool = False,
    max_jobs: Optional[int] = None,
    time_budget_min: Optional[float] = None,
    shard_index: int = 0,
    num_shards: int = 1,
    mode_b1_csv: Optional[Path] = None,
    cad_dir: Optional[Path] = None,
    open_meshes_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute pending/failed jobs in the sweep manifest with atomic per-job checkpointing."""
    if not cpu_dry_run and str(device).startswith("cuda"):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Live GPU sweep requires PyTorch with CUDA installed.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Live GPU sweep requested --device {device!r}, but torch.cuda.is_available() is False. "
                "Pass --plan-only or --cpu-dry-run explicitly on CPU-only machines."
            )

    manifest_path = out_dir / "sweep_manifest.json"
    sweep_csv = out_dir / "full_sweep_metrics.csv"
    track_c_csv = out_dir / "track_c_analytic_metrics.csv"

    cad_gen = TrackBCADGenerator()
    if cad_dir is not None and not manifest.get("cad_dir"):
        cad_meta = _sync_cad_dir_metadata(cad_dir, cad_gen)
        manifest["cad_dir"] = cad_meta["cad_dir"]
        manifest["cad_metadata_cache"] = cad_meta["metadata_cache_path"]
        _atomic_write_json(manifest_path, manifest)
    t_start = time.perf_counter()
    completed_this_session = 0
    failed_this_session = 0
    budget_reached = False

    jobs = manifest.get("jobs", [])
    for idx, job in enumerate(jobs):
        if idx % max(num_shards, 1) != shard_index:
            continue
        if job.get("status") == "COMPLETED":
            continue
        if max_jobs is not None and completed_this_session >= max_jobs:
            budget_reached = True
            break
        if time_budget_min is not None and ((time.perf_counter() - t_start) / 60.0) >= time_budget_min:
            budget_reached = True
            break

        job["status"] = "RUNNING"
        job["started_unix"] = time.time()
        _atomic_write_json(manifest_path, manifest)

        j_t0 = time.perf_counter()
        try:
            track = str(job.get("track"))
            if track in ("B", "A"):
                row = _execute_track_b_or_a_job(
                    job=job,
                    out_dir=out_dir,
                    renders_dir=renders_dir,
                    track_a_dir=track_a_dir,
                    cad_gen=cad_gen,
                    device=device,
                    cpu_dry_run=cpu_dry_run,
                )
                _append_row_csv(sweep_csv, row)
            elif track == "C":
                row_c = _execute_track_c_job(job)
                _append_row_csv(track_c_csv, row_c)
            elif track == "ABLATION":
                _execute_ablation_job(
                    job=job,
                    out_dir=out_dir,
                    sweep_csv=sweep_csv,
                    device=device,
                    seeds=manifest.get("seeds", [42, 100, 2027]),
                    cpu_dry_run=cpu_dry_run,
                    mode_b1_csv=mode_b1_csv,
                    open_meshes_dir=open_meshes_dir,
                )
            else:
                raise ValueError(f"Unknown track in manifest job: {track!r}")

            job["status"] = "COMPLETED"
            job["wall_time_s"] = round(time.perf_counter() - j_t0, 3)
            job["finished_unix"] = time.time()
            job.pop("error", None)
            completed_this_session += 1
        except Exception as exc:
            job["status"] = "FAILED"
            job["wall_time_s"] = round(time.perf_counter() - j_t0, 3)
            job["finished_unix"] = time.time()
            job["error"] = f"{type(exc).__name__}: {exc}"
            failed_this_session += 1
            print(f"[FAILED] {job['job_id']}: {job['error']}", file=sys.stderr)
        finally:
            _atomic_write_json(manifest_path, manifest)

    # Run combined summary/multiplicity pass into ab_out_dir once all individual ablation jobs complete
    ablation_jobs = [j for j in jobs if j.get("track") == "ABLATION"]
    if (
        ablation_jobs
        and not budget_reached
        and all(j.get("status") == "COMPLETED" for j in ablation_jobs)
        and manifest.get("combined_ablation_summary", {}).get("status") != "COMPLETED"
    ):
        requested_ablations = [str(j["object_id"]) for j in ablation_jobs]
        c_t0 = time.perf_counter()
        try:
            ab_out_dir = _execute_combined_ablation_summary(
                ablations=requested_ablations,
                out_dir=out_dir,
                sweep_csv=sweep_csv,
                device=device,
                seeds=manifest.get("seeds", [42, 100, 2027]),
                cpu_dry_run=cpu_dry_run,
                mode_b1_csv=mode_b1_csv,
                open_meshes_dir=open_meshes_dir,
            )
            manifest["combined_ablation_summary"] = {
                "status": "COMPLETED",
                "ablations": requested_ablations,
                "out_dir": str(ab_out_dir),
                "summary_json": str(ab_out_dir / "ablations_a1_to_a6_summary.json"),
                "multiplicity_csv": str(ab_out_dir / "multiplicity_holm_bh_fdr_table.csv"),
                "wall_time_s": round(time.perf_counter() - c_t0, 3),
                "finished_unix": time.time(),
            }
        except Exception as exc:
            manifest["combined_ablation_summary"] = {
                "status": "FAILED",
                "ablations": requested_ablations,
                "error": f"{type(exc).__name__}: {exc}",
                "wall_time_s": round(time.perf_counter() - c_t0, 3),
                "finished_unix": time.time(),
            }
            failed_this_session += 1
            print(f"[FAILED] combined_ablation_summary: {exc}", file=sys.stderr)
        finally:
            _atomic_write_json(manifest_path, manifest)

    summary = {
        "completed_this_session": completed_this_session,
        "failed_this_session": failed_this_session,
        "total_completed": sum(1 for j in jobs if j.get("status") == "COMPLETED"),
        "total_failed": sum(1 for j in jobs if j.get("status") == "FAILED"),
        "total_pending": sum(1 for j in jobs if j.get("status") == "PENDING"),
        "budget_reached": budget_reached,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "manifest_path": str(manifest_path),
        "cad_dir": manifest.get("cad_dir"),
        "cad_metadata_cache": manifest.get("cad_metadata_cache"),
        "combined_ablation_summary": manifest.get("combined_ablation_summary"),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PhysCert-3D Full H200 / Kaggle Sweep Orchestrator")
    parser.add_argument("--tracks", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    parser.add_argument("--ablations", nargs="+", default=["A1", "A2", "A3", "A4", "A5", "A6"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2027])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--renders-dir", default="data/track_b_renders")
    parser.add_argument(
        "--cad-dir",
        default="data/track_b_cad_suite",
        help="Track B CAD suite directory (resolved path logged in manifest and Track B CAD metadata cached there)",
    )
    parser.add_argument("--track-a-dir", default="data/fydp20")
    parser.add_argument("--mode-b1-csv", default=None, help="Optional live Mode B1 VLM output CSV for Ablation A5")
    parser.add_argument(
        "--open-meshes-dir",
        default=None,
        help="Optional directory of reconstructed open meshes (*.ply/*.obj) forwarded to Ablation A2",
    )
    parser.add_argument("--resume", action="store_true", help="Preserve COMPLETED jobs in existing sweep_manifest.json")
    parser.add_argument("--plan-only", action="store_true", help="Generate checkpoint manifest without launching GPU jobs")
    parser.add_argument("--cpu-dry-run", action="store_true", help="Run explicit synthetic CPU dry-run (tags cpu_synthetic_dry_run)")
    parser.add_argument("--max-jobs", type=int, default=None, help="Maximum jobs to execute in this session (Kaggle chunking)")
    parser.add_argument("--time-budget-min", type=float, default=None, help="Graceful stop budget in minutes (e.g. 480 on Kaggle)")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based worker shard index")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel worker shards")
    args = parser.parse_args()

    default_out = "results/dry_run_sweep_cpu" if args.cpu_dry_run else "results/full_sweep_h200"
    out_dir = Path(args.out_dir or default_out)
    cad_dir_path = Path(args.cad_dir) if args.cad_dir else None
    open_meshes_path = Path(args.open_meshes_dir) if args.open_meshes_dir else None
    manifest = build_sweep_manifest(
        out_dir=out_dir,
        tracks=args.tracks,
        ablations=args.ablations,
        seeds=args.seeds,
        device=args.device,
        resume=args.resume,
        cad_dir=cad_dir_path,
    )
    print(
        f"Generated sweep manifest with {manifest['total_jobs']} checkpointable jobs "
        f"(restored {manifest['resumed_completed_jobs']} COMPLETED) at {out_dir / 'sweep_manifest.json'}"
    )
    if args.plan_only:
        return

    summary = execute_sweep(
        manifest=manifest,
        out_dir=out_dir,
        renders_dir=Path(args.renders_dir),
        track_a_dir=Path(args.track_a_dir),
        device=args.device,
        cpu_dry_run=args.cpu_dry_run,
        max_jobs=args.max_jobs,
        time_budget_min=args.time_budget_min,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        mode_b1_csv=Path(args.mode_b1_csv) if args.mode_b1_csv else None,
        cad_dir=cad_dir_path,
        open_meshes_dir=open_meshes_path,
    )
    if summary["failed_this_session"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
