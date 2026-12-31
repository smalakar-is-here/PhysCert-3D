"""Router features measured ONLY from the inputs of a reconstruction: its images, masks and cameras. No CAD, no true box.
DEFINITIONS FIXED 2026-12-23 BEFORE any relation to error, loss or routing was computed; not to be changed afterwards.
Views = exactly the views the mesh was reconstructed from (Track B: all 30 or all 12; none is held out).
Rendered silhouette = first ray hit through each pixel centre (u+.5, v+.5). Per-view values are averaged over views.
  iou          |S & M| / |S | M|, S = rendered silhouette, M = input mask
  solidity_sim min(a,b)/max(a,b), a,b = area / convex-hull area of S and M
  ar_err       |r_S - r_M| / r_M, r = ratio of the principal standard deviations of the pixel coordinates; at most 1
  edge_f1      F1 of the two contours at a 2-pixel tolerance
  fsvr         share of mesh faces whose centroid projects onto background (farther than 1 px from M) in >= 1 view
  sigma_mv     photo-consistency: 4096 area-uniform surface points (seed 42); for points visible (first hit, 0.5% of mesh
               diagonal) inside M in >= 2 views: std of the image colour over those views (mean of RGB, 0-1), averaged
An empty render gives iou = solidity_sim = edge_f1 = 0 and ar_err = 1; no point seen twice gives sigma_mv = 1."""
import json
import numpy as np, open3d as o3d
from pathlib import Path
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import ConvexHull, QhullError

def load_views(rig):
    t = json.loads((rig / "transforms.json").read_text()); K = np.array([[t["fl_x"], 0, t["cx"]], [0, t["fl_y"], t["cy"]], [0, 0, 1.0]]); out = []
    for f in t["frames"]:
        out.append(dict(K=K, w2c=np.array(f["w2c_opencv"], float), mask=np.asarray(Image.open(rig / f["mask_path"]).convert("L")) > 127, rgb=np.asarray(Image.open(rig / f["file_path"]).convert("RGB")).astype(np.float32) / 255))
    return out
def solidity(m):
    y, x = np.nonzero(m)
    try: return len(x) / ConvexHull(np.concatenate([np.c_[x + a, y + b] for a in (0, 1) for b in (0, 1)])).volume
    except QhullError: return 0.0
def aspect(m):
    y, x = np.nonzero(m); w = np.linalg.eigvalsh(np.cov(np.c_[x, y].T) + np.eye(2) / 12); return float(np.sqrt(w[1] / w[0]))
edge = lambda m: m & ~nd.binary_erosion(m, border_value=0)

def features(verts, faces, views, seed=42):
    v, f = np.asarray(verts, float), np.asarray(faces, np.int64); sc = o3d.t.geometry.RaycastingScene(nthreads=1); sc.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    tri = v[f]; cen = tri.mean(1); ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1); rng = np.random.default_rng(seed)
    k = rng.choice(len(f), 4096, p=ar / ar.sum()); a, b = rng.random((2, 4096)); s = a + b > 1; a[s], b[s] = 1 - a[s], 1 - b[s]; P = tri[k, 0] + a[:, None] * (tri[k, 1] - tri[k, 0]) + b[:, None] * (tri[k, 2] - tri[k, 0])
    tol = .005 * np.linalg.norm(v.max(0) - v.min(0)); viol = np.zeros(len(f), bool); R = []; n, s1, s2 = np.zeros(4096), np.zeros((4096, 3)), np.zeros((4096, 3))
    for q in views:
        K, W, M = q["K"], q["w2c"], q["mask"]; h, w = M.shape; C = np.linalg.inv(W); o = C[:3, 3]; uu, vv = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
        d = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1) @ C[:3, :3].T
        S = np.isfinite(sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(o, d.shape), d], -1).astype(np.float32)), nthreads=1)["t_hit"].numpy())
        def proj(X): Y = X @ W[:3, :3].T + W[:3, 3]; z = Y[:, 2]; g = z > 1e-6; z = np.where(g, z, 1); i, j = np.floor(K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int), np.floor(K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int); g &= (i >= 0) & (i < w) & (j >= 0) & (j < h); return np.where(g, i, 0), np.where(g, j, 0), g
        i, j, g = proj(cen); viol |= g & ~nd.binary_dilation(M, np.ones((3, 3), bool))[j, i]
        if S.any():
            e1, e2 = edge(S), edge(M); pr = (nd.distance_transform_edt(~e2)[e1] <= 2).mean(); rc = (nd.distance_transform_edt(~e1)[e2] <= 2).mean(); p1, p2 = solidity(S), solidity(M); r1, r2 = aspect(S), aspect(M)
            R.append([(S & M).sum() / (S | M).sum(), min(p1, p2) / max(p1, p2), min(abs(r1 - r2) / r2, 1), 2 * pr * rc / max(pr + rc, 1e-12)])
        else: R.append([0, 0, 1, 0])
        i, j, g = proj(P); D = P - o; L = np.linalg.norm(D, axis=1); t = sc.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(o, P.shape), D / L[:, None]].astype(np.float32)), nthreads=1)["t_hit"].numpy(); g &= M[j, i] & (t >= L - tol)
        c = q["rgb"][j, i] * g[:, None]; n += g; s1 += c; s2 += c * c
    m = n >= 2; sd = np.sqrt(np.maximum(s2[m] / n[m, None] - (s1[m] / n[m, None]) ** 2, 0)).mean() if m.any() else 1.0; r = np.mean(R, 0)
    return dict(iou=float(r[0]), solidity_sim=float(r[1]), ar_err=float(r[2]), edge_f1=float(r[3]), fsvr=float(viol.mean()), sigma_mv=float(sd), points_seen_twice=float(m.mean()))
