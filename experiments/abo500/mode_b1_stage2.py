"""Mode B1 stage 2 (CPU): replay stage-1 answers through the project's own estimator on
each reconstructed 30-view, seed-42 mesh (VH-v4, NeuS-facto, 2DGS-Closed).

A mesh is used only if its homogeneous CoM reproduces the com_err_pct_L already stored in
full_sweep_metrics.csv (right file, right frame). Both Mode A and Mode B1 CoMs come from the
same voxel grid of the reconstructed mesh; ground truth is used for scoring only.
"""
import argparse, json, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh

from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
from physcert3d.physics import mode_b1_vlm as mb

LIVE = Path("/tmp/physcert3d_env/live/results")
D = Path("/tmp/physcert3d_env/mode_b1")
PARADIGMS = ("VH-v4", "NeuS-facto", "2DGS-Closed")
MAX_CELLS = 30_000_000
RES, MESH_TOL_PCT, VOX_TOL_PCT = 128, 0.05, 0.75


class ReplayMasks(mb.PartMaskExtractor):
    def __init__(self, masks): self.masks = masks
    def extract_masks(self, views): return self.masks


class ReplayVLM(mb.VLMMaterialQueryClient):
    def __init__(self, obs): self.obs = {(o.view_id, o.part_id): o for o in obs}
    def query_part(self, crop, *, part_id, view_id, mask_quality=1.0, object_context=None):
        return self.obs[(view_id, part_id)]


def voxelize(mesh, res, refine=1):
    """Solid occupancy by z-column crossing parity at voxel centres."""
    # Cubic voxels on a non-cubic grid: at least `res` cells on the longest side and 8 across the
    # thinnest, so sheet-like tools are resolved; capped at MAX_CELLS. Same rule for every object.
    lo, hi = mesh.bounds
    ext = hi - lo
    h = max(min(float(ext.max()) / (res - 2), float(ext.min()) / 8) / refine, float(np.prod(ext) / MAX_CELLS) ** (1 / 3))
    n = np.ceil(ext / h).astype(int) + 2
    nx, ny, nz = (int(q) for q in n)
    org = (lo + hi) / 2 - h * n / 2
    # irrational sub-voxel shift keeps rays off vertices and edges
    sx, sy = h * 1.2345e-4, h * 2.7183e-4
    T = mesh.triangles.astype(np.float64)
    cross = np.zeros((nx, ny, nz + 1), dtype=np.int16)
    # vectorised over triangles; same crossing test as the original per-triangle loop
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    lo2, hi2 = T[:, :, :2].min(1), T[:, :, :2].max(1); sh = np.array([sx, sy])
    q0 = np.maximum(np.ceil((lo2 - sh - org[:2]) / h - .5).astype(np.int64), 0)
    q1 = np.minimum(np.floor((hi2 - sh - org[:2]) / h - .5).astype(np.int64), [nx - 1, ny - 1])
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    w = q1 - q0 + 1
    use = np.flatnonzero((w > 0).all(1) & (det != 0))
    cnt = w[use, 0] * w[use, 1]; ends = np.cumsum(cnt); start = 0
    while start < len(use):
        base = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, base + 5_000_000, side="right")))
        t, k = use[start:stop], cnt[start:stop]
        r = np.repeat(t, k); off = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
        ii, jj = q0[r, 0] + off // w[r, 1], q0[r, 1] + off % w[r, 1]
        px, py = org[0] + (ii + .5) * h + sx, org[1] + (jj + .5) * h + sy
        A, B, C, dt = a[r], b[r], c[r], det[r]
        u = ((px - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (py - A[:, 1])) / dt
        v = ((B[:, 0] - A[:, 0]) * (py - A[:, 1]) - (px - A[:, 0]) * (B[:, 1] - A[:, 1])) / dt
        ok = (u >= 0) & (v >= 0) & (u + v <= 1)
        z = A[ok, 2] + u[ok] * (B[ok, 2] - A[ok, 2]) + v[ok] * (C[ok, 2] - A[ok, 2])
        kz = np.clip(np.ceil((z - org[2]) / h - .5), 0, nz).astype(int)
        np.add.at(cross, (ii[ok], jj[ok], kz), 1)
        start = stop
    return (np.cumsum(cross, axis=2, dtype=np.int16)[:, :, :nz] % 2).astype(bool), h, org


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="*"); ap.add_argument("--stage1", default=str(D / "stage1")); ap.add_argument("--out", required=True)
    ap.add_argument("--worker", type=int, default=0); ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    sweep = pd.read_csv(LIVE / "full_sweep_h200/full_sweep_metrics.csv")
    sweep = sweep[(sweep.views == 30) & (sweep.seed == 42) & sweep.paradigm.isin(PARADIGMS)]
    dirs = {}
    for pat in ("full_sweep_h200/shard_*/jobs/*", "kaggle_2dgs_p9/*/results/*/jobs/*", "kaggle_neus_raw_outputs/out/*/results/*/jobs/*"):
        for p in LIVE.glob(pat): dirs.setdefault(p.name, []).append(p)
    objs = {o.object_id: o for o in TrackBCADGenerator().build_all()}
    todo = (a.objects or sorted(objs))[a.worker::a.workers]
    rows, bad = [], []
    for oid in todo:
        s1 = Path(a.stage1) / f"{oid}.pkl"
        if not s1.exists(): bad.append((oid, "no stage-1 answers")); continue
        st = pickle.load(open(s1, "rb")); gt = objs[oid].physics
        L, cgt = float(gt.bbox_diagonal_m), np.asarray(gt.com_m, float)
        for _, r in sweep[sweep.object_id == oid].iterrows():
            hit = None; seen = []
            for d in dirs.get(r.job_id, []):
                for f in sorted(d.rglob("*.ply")):
                    if f.name == "oriented_surfels.ply": continue
                    m = trimesh.load(f, process=False)
                    if not isinstance(m, trimesh.Trimesh) or not len(m.faces): continue
                    e = float(np.linalg.norm(m.center_mass - cgt) / L * 100); seen.append(round(e, 3))
                    if abs(e - r.com_err_pct_L) <= MESH_TOL_PCT: hit = (f, m); break
                if hit: break
            if not hit: bad.append((r.job_id, f"no mesh reproduces {r.com_err_pct_L:.3f}; saw {seen}")); continue
            f, m = hit
            # numerical convergence only (grid CoM vs the mesh's own CoM); ground truth is not involved
            vox = float("inf")
            for refine in (1, 2, 4):
                occ, h, org = voxelize(m, RES, refine)
                if not occ.any(): continue
                ca = org + (np.argwhere(occ).mean(0) + .5) * h
                vox = float(np.linalg.norm(ca - m.center_mass) / L * 100)
                if vox <= VOX_TOL_PCT: break
            if vox > VOX_TOL_PCT: bad.append((r.job_id, f"voxel CoM off by {vox:.2f}% L")); continue
            est = mb.ModeB1VLMEstimator(ReplayMasks(st["masks"]), ReplayVLM(st["obs"]), voxel_resolution=RES, dry_run=False)
            b = est.estimate(st["views"], occupancy_grid=occ, voxel_size=h, origin=org)
            cb = np.asarray(b.com, float)
            rows.append({"object_id": oid, "category": objs[oid].category, "paradigm": r.paradigm, "job_id": r.job_id,
                "c_mode_a_x": ca[0], "c_mode_a_y": ca[1], "c_mode_a_z": ca[2], "c_mode_b1_x": cb[0], "c_mode_b1_y": cb[1], "c_mode_b1_z": cb[2],
                "sigma_vlm": b.sigma_vlm_com_norm, "sigma_vlm_kg_m3": b.sigma_vlm, "mass_b1_kg": b.mass_kg, "mass_gt_kg": float(gt.mass_kg),
                "n_parts": len(b.part_estimates), "err_a_pct_L": float(np.linalg.norm(ca - cgt) / L * 100), "err_b1_pct_L": float(np.linalg.norm(cb - cgt) / L * 100),
                "csv_err_pct_L": r.com_err_pct_L, "voxel_com_dev_pct_L": vox, "voxel_mm": h * 1000, "refine": refine, "grid": "x".join(map(str, occ.shape)), "mesh": str(f.relative_to(LIVE)),
                "vlm_model": st["obs"][0].model_name, "execution_mode": "live_gpu", "data_provenance": "live_gpu_mode_b1_local_vlm"})
            q = rows[-1]; print(f"{r.job_id} A={q['err_a_pct_L']:.2f} B1={q['err_b1_pct_L']:.2f} parts={q['n_parts']} vox={vox:.3f} grid={occ.shape}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    Path(a.out + ".problems.json").write_text(json.dumps(bad, indent=1))
    print("STAGE2_DONE rows", len(rows), "problems", bad, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
