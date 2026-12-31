#!/usr/bin/env python3
"""Post-evaluation of retained Track B meshes: Chamfer distance and static tipping-margin error (H200 CPU).

For every row of results/full_sweep_h200/full_sweep_metrics.csv (539 live reconstructions) the evaluated mesh
is located in the job directory of the site that produced the merged row (H200 shard dirs or Kaggle outputs):
  VH-v4 -> *visual_hull_v4.ply, NeuS-facto -> *neus_facto.ply, 2DGS-Closed -> closures/spr_visibility_carving/mesh.ply,
  DUSt3R-Closed -> the exported mesh .ply.
Chamfer: symmetric mean nearest-neighbour distance (mm) between 20k area-weighted surface samples of the
reconstruction and of the CAD outer surface (outer_envelope_mesh if defined, else the combined part mesh);
defined for every mesh. Tipping: compute_static_tipping_margin_error(c_hat, c_gt, support polygon of the CAD
bottom footprint via run_ablations_a1_to_a6._support_polygon_2d) with c_hat = uniform-density polyhedral CoM of
the reconstruction; only for watertight meshes (Patch #7 T(M)=0 rule). Fixed seed 42.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("/home/suza/physcert3d_paper2")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
LIVE = Path("/tmp/physcert3d_env/live/results")
RES = ROOT / "results" / "full_sweep_h200"
OUT = RES / "posteval_chamfer_tipping.csv"
N_SAMPLES, SEED = 20000, 42

_CATALOG = None


def catalog():
    global _CATALOG
    if _CATALOG is None:
        from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
        g = TrackBCADGenerator()
        _CATALOG = {oid: g.build_object(oid) for oid in g.list_object_ids()}
    return _CATALOG


def index_job_dirs() -> dict:
    idx = {}
    roots = sorted((RES).glob("shard_*_of_4/jobs")) + sorted((LIVE / "kaggle_2dgs_p9").rglob("jobs")) + \
        sorted((LIVE / "kaggle_neus_raw_outputs").rglob("jobs"))
    for r in roots:
        site = "h200" if "shard_" in str(r) else "kaggle"
        for d in r.iterdir():
            if d.is_dir():
                idx.setdefault((d.name, site), []).append(d)
    return idx


def pick_mesh(job_dir: Path, paradigm: str):
    if paradigm == "2DGS-Closed":
        c = list(job_dir.glob("closures/spr_visibility_carving/mesh.ply"))
    elif paradigm == "VH-v4":
        c = list(job_dir.glob("*visual_hull_v4.ply"))
    elif paradigm == "NeuS-facto":
        c = list(job_dir.glob("*neus_facto.ply"))
    else:
        c = [p for p in job_dir.rglob("*.ply") if "surfel" not in p.name and "point" not in p.name]
    return c[0] if len(c) == 1 else (sorted(c, key=lambda p: -p.stat().st_size)[0] if c else None)


def sample(v, f, n, seed):
    m = trimesh.Trimesh(vertices=v, faces=f, process=False)
    pts, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    return pts


def eval_row(args):
    job_id, oid, paradigm, watertight, mesh_path = args
    from physcert3d.physics.inertia_and_robotics import compute_polyhedral_inertia, compute_static_tipping_margin_error
    from run_ablations_a1_to_a6 import _support_polygon_2d
    out = {"job_id": job_id, "mesh_path": str(mesh_path) if mesh_path else "", "chamfer_mm": np.nan,
           "tipping_abs_margin_err_mm": np.nan, "tipping_stability_mismatch": np.nan, "tipping_tilt_err_deg": np.nan,
           "posteval_status": "ok"}
    if mesh_path is None:
        out["posteval_status"] = "mesh_not_found"
        return out
    cad = catalog()[oid]
    ref = cad.outer_envelope_mesh if cad.outer_envelope_mesh is not None else cad.combined_mesh()
    m = trimesh.load(str(mesh_path), process=False, force="mesh")
    v, f = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    if len(f) == 0:
        out["posteval_status"] = "empty_mesh"
        return out
    a = sample(v, f, N_SAMPLES, SEED)
    b = sample(np.asarray(ref.vertices, float), np.asarray(ref.faces, np.int64), N_SAMPLES, SEED + 1)
    out["chamfer_mm"] = 1000.0 * 0.5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())
    if bool(watertight):
        gt = cad.physics
        try:
            c_hat = np.asarray(compute_polyhedral_inertia(v, f, density=1000.0).com, float)
            cv = np.asarray(cad.combined_mesh().vertices, float)
            r = compute_static_tipping_margin_error(c_hat, np.asarray(gt.com_m, float), _support_polygon_2d(cv),
                                                    support_plane_z=float(cv[:, 2].min()))
            out["tipping_abs_margin_err_mm"] = float(r.abs_margin_error_mm)
            out["tipping_stability_mismatch"] = float(bool(r.stability_mismatch))
            out["tipping_tilt_err_deg"] = float(r.critical_tilt_error_deg)
        except Exception as e:  # recorded, never silently dropped
            out["posteval_status"] = f"tipping_error:{type(e).__name__}"
    return out


def main() -> int:
    df = pd.read_csv(RES / "full_sweep_metrics.csv")
    idx = index_job_dirs()
    tasks = []
    for _, r in df.iterrows():
        site = "h200" if str(r["compute_site"]).startswith("h200") else "kaggle"
        dirs = idx.get((r["job_id"], site), [])
        src = str(r.get("source", ""))
        if site == "kaggle" and ":" in src and len(dirs) > 1:  # same job re-run on several kernels: use the merged one
            slug = src.split(":", 1)[1].replace("/", "__")
            dirs = [d for d in dirs if slug in str(d)] or dirs
        assert site == "kaggle" or len(dirs) <= 1, (r["job_id"], dirs)
        mp = pick_mesh(dirs[0], r["paradigm"]) if dirs else None
        tasks.append((r["job_id"], r["object_id"], r["paradigm"], bool(r["watertight"]), mp))
    n_multi = sum(len(idx.get((r["job_id"], "kaggle"), [])) > 1 for _, r in df.iterrows())
    print(f"kaggle jobs with several candidate dirs (resolved via merged 'source'): {n_multi}", flush=True)
    print(f"rows={len(tasks)} mesh_found={sum(t[4] is not None for t in tasks)}", flush=True)
    catalog()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(eval_row, tasks, chunksize=4))
    out = pd.DataFrame(rows)
    out = df[["job_id", "object_id", "category", "paradigm", "views", "seed", "compute_site", "watertight"]].merge(out, on="job_id")
    out["execution_mode"] = "live_gpu_meshes_cpu_posteval"
    out.to_csv(OUT, index=False)
    print(out.groupby("paradigm")[["chamfer_mm", "tipping_abs_margin_err_mm", "tipping_stability_mismatch"]].agg(["count", "mean"]).to_string())
    print(out["posteval_status"].value_counts().to_string())
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
