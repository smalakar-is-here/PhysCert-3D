"""ABO-500 test scenes -> Track B conventions. Uses ONLY images (RGBA) and cameras from the official archive.
The archive's captions, candidate materials, thickness hints, depth, point clouds and features are never read."""
import io, json
import numpy as np
from PIL import Image
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
SIZE, BG = 512, np.array([245, 246, 248], float)     # Track B image size and background

def load_scene(z, sid):
    root = f"abo_500/scenes/{sid}/"; tf = json.loads(z.read(root + "transforms.json")); s = SIZE / tf["w"]
    assert tf["w"] == tf["h"] and not any(tf.get(k, 0) for k in ("k1", "k2", "k3", "k4", "p1", "p2"))
    # archive: pixel i centred at i (cx = (w-1)/2); project: pixel i centred at i + 0.5
    K = np.array([[tf["fl_x"] * s, 0, (tf["cx"] + .5) * s], [0, tf["fl_y"] * s, (tf["cy"] + .5) * s], [0, 0, 1.0]]); out = []
    for f in sorted(tf["frames"], key=lambda f: f["file_path"]):
        a = np.asarray(Image.open(io.BytesIO(z.read(root + f["file_path"]))).convert("RGBA")).astype(float)
        al = a[..., 3:] / 255; rgb = a[..., :3] * al + BG * (1 - al); k = tf["w"] // SIZE
        rgb = rgb.reshape(SIZE, k, SIZE, k, 3).mean((1, 3)); m = al.reshape(SIZE, k, SIZE, k).mean((1, 3)) > .5
        c2w = np.array(f["transform_matrix"], float) @ np.diag([1., -1, -1, 1])
        out.append(dict(id="view_" + f["file_path"].rsplit("_", 1)[1][:-4].zfill(3), rgb=np.rint(rgb).astype(np.uint8), mask=m, w2c=np.linalg.inv(c2w), c2w=c2w))
    return K, out

def silhouette_box(K, views, pad=.02):
    """Axis-aligned bounds of the intersection of convexified silhouette cones (6 LPs); always contains the object."""
    A = []
    for v in views:
        ys, xs = np.nonzero(v["mask"])
        if len(xs) == 0: continue
        c = np.concatenate([np.c_[xs + dx, ys + dy] for dx in (0, 1) for dy in (0, 1)]).astype(float); eq = ConvexHull(c).equations; P = K @ v["w2c"][:3]
        h, w = v["mask"].shape; tol = 1e-9
        eq = [n for n, on in ((n, None) for n in eq) if not ((abs(abs(n[0]) - 1) < tol and (abs(n[2]) < tol or abs(abs(n[2]) - w) < tol)) or (abs(abs(n[1]) - 1) < tol and (abs(n[2]) < tol or abs(abs(n[2]) - h) < tol)))]  # image border is not object boundary
        A += [n[0] * P[0] + n[1] * P[1] + n[2] * P[2] for n in eq] + [-P[2]]
    A = np.array(A); A /= np.linalg.norm(A[:, :3], axis=1, keepdims=True); r = np.zeros((2, 3))
    for k in range(3):
        for j, s in ((0, 1.), (1, -1.)):
            c = np.zeros(3); c[k] = s; q = linprog(c, A_ub=A[:, :3], b_ub=-A[:, 3], bounds=[(None, None)] * 3, method="highs")
            if q.status: raise RuntimeError(q.message)
            r[j, k] = q.x[k]
    p = pad * (r[1] - r[0]); return r[0] - p, r[1] + p
