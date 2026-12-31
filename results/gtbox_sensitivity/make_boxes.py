"""Silhouette-only boxes for all 45 Track B objects and both view rigs. TRAIN masks and cameras only."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
from PIL import Image
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
ROOT, PAD = Path(sys.argv[1]), 0.02

def silhouette_box(views):
    A = []
    for v in views:
        ys, xs = np.nonzero(np.asarray(v.mask) > 0)
        c = np.unique(np.concatenate([np.c_[xs + dx, ys + dy] for dx in (0, 1) for dy in (0, 1)]), axis=0).astype(float); P = v.K @ v.w2c[:3]
        A += [n[0] * P[0] + n[1] * P[1] + n[2] * P[2] for n in ConvexHull(c).equations] + [-P[2]]
    A = np.array(A); A /= np.linalg.norm(A[:, :3], axis=1, keepdims=True); r = np.zeros((2, 3))
    for k in range(3):
        for j, s in ((0, 1.), (1, -1.)):
            c = np.zeros(3); c[k] = s; q = linprog(c, A_ub=A[:, :3], b_ub=-A[:, 3], bounds=[(None, None)] * 3, method="highs")
            if q.status: raise RuntimeError(q.message)
            r[j, k] = q.x[k]
    p = PAD * (r[1] - r[0]); return r[0] - p, r[1] + p


def one(a):
    o, n = a; d = ROOT / o / f"hemisphere_{n}"; t = json.loads((d / "transforms.json").read_text()); K = np.array([[t["fl_x"], 0, t["cx"]], [0, t["fl_y"], t["cy"]], [0, 0, 1.0]])
    v = [N(K=K, w2c=np.array(f["w2c_opencv"], float), mask=(np.asarray(Image.open(d / f["mask_path"]).convert("L")) > 127)) for f in t["frames"] if f["split"] == "train"]
    lo, hi = silhouette_box(v); return f"{o}|{n}", {"lo": lo.tolist(), "hi": hi.tolist(), "n_train": len(v)}
if __name__ == "__main__":
    J = [(o.name, n) for o in sorted(ROOT.iterdir()) if o.is_dir() for n in (30, 12)]
    with Pool(8) as p: R = dict(p.imap_unordered(one, J))
    Path(sys.argv[2]).write_text(json.dumps(dict(sorted(R.items())), indent=0)); print("BOXES", len(R))
