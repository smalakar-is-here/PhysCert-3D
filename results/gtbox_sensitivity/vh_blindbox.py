"""Sensitivity: VH-v4 on Track B (30 views, seed 42) with (a) the ground-truth CAD bounding box as grid volume,
as in the sweep (control: must reproduce the stored CSV), and (b) a box computed from the TRAIN silhouettes only.
(b) = exact axis-aligned bounds (6 linear programs) of the intersection of the convexified silhouette cones,
which always contains the object, padded by 2% per side. No other change."""
import csv, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, trimesh
from PIL import Image
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
import physcert3d.paradigms.runner_neus_and_dust3r as R
ROOT = Path(sys.argv[1]); CSV = Path(sys.argv[2]); OUT = Path(sys.argv[3])
PAD = 0.02

def silhouette_box(views):
    A = []
    for v in views:
        ys, xs = np.nonzero(np.asarray(v.mask) > 0)
        c = np.unique(np.concatenate([np.c_[xs + dx, ys + dy] for dx in (0, 1) for dy in (0, 1)]), axis=0).astype(float)
        eq = ConvexHull(c).equations                       # n.(u,v) + d <= 0 inside
        P = v.K @ v.w2c[:3]                                # homogeneous pixel = P [X;1], u = fx x/z + cx
        A += [n[0] * P[0] + n[1] * P[1] + n[2] * P[2] for n in eq] + [-P[2]]
    A = np.array(A); A /= np.linalg.norm(A[:, :3], axis=1, keepdims=True)
    lo, hi = np.zeros(3), np.zeros(3)
    for k in range(3):
        for s, t in ((1, lo), (-1, hi)):
            c = np.zeros(3); c[k] = s
            r = linprog(c, A_ub=A[:, :3], b_ub=-A[:, 3], bounds=[(None, None)] * 3, method="highs")
            if r.status != 0: raise RuntimeError(f"LP {r.message}")
            t[k] = r.x[k]
    p = PAD * (hi - lo); return lo - p, hi + p

def load(oid):
    root = ROOT / "data/track_b_renders" / oid / "hemisphere_30"; tf = json.loads((root / "transforms.json").read_text()); out = []
    K = np.array([[tf["fl_x"], 0, tf["cx"]], [0, tf["fl_y"], tf["cy"]], [0, 0, 1.0]])
    for f in tf["frames"]:
        if f["split"] != "train": continue
        m = (np.asarray(Image.open(root / f["mask_path"]).convert("L")) > 127).astype(np.uint8)
        out.append(R.CameraView(str(f["view_id"]), K.copy(), np.array(f["w2c_opencv"], float), int(tf["w"]), int(tf["h"]), "train", mask=m))
    return out

def one(oid):
    try:
        gt = TrackBCADGenerator().build_object(oid); g = gt.physics; views = load(oid)
        L, c, V = float(g.bbox_diagonal_m), np.asarray(g.com_m, float), float(g.volume_m3)
        gb = np.asarray(g.bbox_min_m, float), np.asarray(g.bbox_max_m, float); sb = silhouette_box(views)
        row = {"object_id": oid, "category": gt.category, "box_contains_object": bool((sb[0] <= gb[0] + 1e-9).all() and (sb[1] >= gb[1] - 1e-9).all()),
               "box_volume_over_gt_box": float(np.prod(sb[1] - sb[0]) / np.prod(gb[1] - gb[0]))}
        for tag, (lo, hi), res in (("gtbox", gb, 64), ("silbox", sb, 64), ("silbox128", sb, 128)):
            r = R.run_visual_hull_v4(R.SceneInput(oid, views, lo, hi), config=R.VisualHullV4Config(voxel_resolution=res), device="cpu", seed=42)
            if len(r.faces) == 0: row.update({f"{tag}_com_pct_L": None, f"{tag}_vol_ratio": 0.0, f"{tag}_wt": False}); continue
            m = trimesh.Trimesh(r.vertices, r.faces, process=False)
            row.update({f"{tag}_com_pct_L": float(np.linalg.norm(m.center_mass - c) / L * 100), f"{tag}_vol_ratio": float(abs(m.volume) / V), f"{tag}_wt": bool(r.is_watertight)})
        return row
    except Exception as e: return {"object_id": oid, "error": repr(e)}

if __name__ == "__main__":
    ref = {r["object_id"]: r for r in csv.DictReader(open(CSV)) if r["paradigm"] == "VH-v4" and r["views"] == "30" and r["seed"] == "42" and r["track"] == "B"}
    ids = sorted(ref)
    with Pool(7) as p: rows = p.map(one, ids, chunksize=1)
    err = [r for r in rows if "error" in r]; ok = [r for r in rows if "error" not in r]
    for r in ok: r["csv_com_pct_L"] = float(ref[r["object_id"]]["com_err_pct_L"]); r["csv_vol_ratio"] = float(ref[r["object_id"]]["volume_ratio"])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ok[0]), extrasaction="ignore", restval=""); w.writeheader(); w.writerows(ok)
    print("objects", len(ok), "errors", err)
    d = [abs(r["gtbox_com_pct_L"] - r["csv_com_pct_L"]) for r in ok]; print("CONTROL max |rerun-csv| com%L", max(d), "n>0.05:", sum(x > .05 for x in d))
    print("box contains object:", sum(r["box_contains_object"] for r in ok), "median box volume ratio", np.median([r["box_volume_over_gt_box"] for r in ok]))
    for cat in ["ALL"] + sorted({r["category"] for r in ok}):
        s = [r for r in ok if cat in ("ALL", r["category"])]; line = [f"{cat} n={len(s)}"]
        for t in ("gtbox", "silbox", "silbox128"):
            e = [r[f"{t}_com_pct_L"] for r in s if r[f"{t}_com_pct_L"] is not None]
            line.append(f"{t}: com mean {np.mean(e):.2f} med {np.median(e):.2f} (n={len(e)}) vol med {np.median([r[f'{t}_vol_ratio'] for r in s]):.2f} wt {sum(r[f'{t}_wt'] for r in s)}")
        print(" | ".join(line))
