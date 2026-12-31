"""glb_render.py <jobs.json> <out> <proc>: public ABO 3D models -> benchmark-style images -> the same hull code and six views as feat_geo.py. No weights."""
import os; os.environ["PYOPENGL_PLATFORM"] = "osmesa"; os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, sys, time, io, urllib.request; from pathlib import Path; from multiprocessing import Pool; import numpy as np; np.infty = np.inf
import trimesh; from PIL import Image
J = json.load(open(sys.argv[1])); O = Path(sys.argv[2]); BUD = float(sys.argv[4]) * 60 if len(sys.argv) > 4 else 1e9; T0 = time.time(); RR = [np.array(r) for r in J["R"]]; URL = "https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/"; SIZE, SS = 512, 1024; K = np.array([[703.35, 0, 256.], [0, 703.35, 256.], [0, 0, 1]]); BG = np.array([245, 246, 248], float)
def views(b):
    import pyrender
    s = trimesh.load(io.BytesIO(b), file_type="glb"); s = s if isinstance(s, trimesh.Scene) else trimesh.Scene(s); X = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]]); s.apply_transform(X); lo, hi = s.bounds; c = (lo + hi) / 2; r = 2.473 * (hi - lo).max(); T = np.eye(4); T[:3, 3] = -c; s.apply_transform(T); u = np.eye(4); u[:3] *= 1 / r; s.apply_transform(u)   # unit camera distance for depth precision
    p = pyrender.Scene.from_trimesh_scene(s, bg_color=[1, 1, 1, 0], ambient_light=[.4] * 3); cam = pyrender.IntrinsicsCamera(1406.7, 1406.7, 512, 512, znear=.05, zfar=4); nc = p.add(cam); L = [p.add(pyrender.DirectionalLight(intensity=i)) for i in (1.6, .8)]; q = pyrender.OffscreenRenderer(SS, SS); out = []
    for R in RR:
        P = np.eye(4); P[:3, :3] = R; P[:3, 3] = R[:, 2]; p.set_pose(nc, P); p.set_pose(L[0], P); D = np.eye(4); D[:3, :3] = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.]]); p.set_pose(L[1], D); rgb, dep = q.render(p, flags=pyrender.RenderFlags.RGBA | pyrender.RenderFlags.SKIP_CULL_FACES)
        al = (dep > 0).astype(float); m = al.reshape(SIZE, 2, SIZE, 2).mean((1, 3)); a = rgb[..., :3].astype(float) * al[..., None] + BG * (1 - al[..., None]); a = a.reshape(SIZE, 2, SIZE, 2, 3).mean((1, 3)); C = P.copy(); C[:3, 3] *= r; C[:3, 3] += c; C = C @ np.diag([1., -1, -1, 1]); out.append(dict(rgb=np.rint(a).astype(np.uint8), mask=m > .5, c2w=C, w2c=np.linalg.inv(C), id=f"view_{len(out):03d}"))
    q.delete(); return out, (hi - lo).tolist()
def one(a):
    from abo_common import silhouette_box; import physcert3d.paradigms.runner_neus_and_dust3r as R
    s, path = a; f = O / "geo" / f"{s}.json"
    if f.exists() or time.time() - T0 > BUD: return s, "skip"
    try:
        t = time.time()
        for k in range(4):
            try: b = urllib.request.urlopen(URL + path, timeout=60).read(); break
            except Exception:
                if k == 3: raise
                time.sleep(3)
        t1 = time.time(); v, tru = views(b); t2 = time.time(); lo, hi = silhouette_box(K, v); dirs = np.array([-q["c2w"][:3, 2] for q in v]); pick = [0]
        while len(pick) < 6: d = np.min([1 - dirs @ dirs[i] for i in pick], axis=0); d[pick] = -1; pick.append(int(np.argmax(d)))
        (O / "views" / s).mkdir(parents=True, exist_ok=True)
        for n, i in enumerate(pick):
            m = v[i]["mask"]; x = v[i]["rgb"].copy(); x[~m] = 255; ys, xs = np.nonzero(m); c = np.array([ys.min() + ys.max(), xs.min() + xs.max()]) / 2; h = max(np.ptp(ys), np.ptp(xs)) / 2 * 1.08 + 2; I = Image.fromarray(x); I = I.crop((int(c[1] - h), int(c[0] - h), int(c[1] + h), int(c[0] + h))) if (c - h).min() >= 0 and (c + h).max() <= SIZE else I; I.save(O / "views" / s / f"{n}.jpg", quality=93)
        cv = [R.CameraView(q["id"], K, q["w2c"], SIZE, SIZE, "train", mask=q["mask"].astype(np.uint8)) for q in v]; r = R.run_visual_hull_v4(R.SceneInput(s, cv, lo, hi), config=R.VisualHullV4Config(voxel_resolution=64), device="cpu", seed=42); m = trimesh.Trimesh(r.vertices, r.faces, process=False); e = m.extents; E = np.linalg.eigvalsh(m.moment_inertia / max(m.volume, 1e-12) ** (5 / 3)); C = m.convex_hull
        f.write_text(json.dumps(dict(scene=s, vol=float(m.volume), area=float(m.area), hull_vol=float(C.volume), hull_area=float(C.area), ex=float(e[0]), ey=float(e[1]), ez=float(e[2]), i1=float(E[0]), i2=float(E[1]), i3=float(E[2]), euler=int(m.euler_number), wt=bool(r.is_watertight), fill=float(np.mean([q["mask"].mean() for q in v])), cut=int(sum(bool(q["mask"][[0, -1]].any() or q["mask"][:, [0, -1]].any()) for q in v)), pick=pick, true_ext=tru, mb=len(b) / 1e6, t=[t1 - t, t2 - t1, time.time() - t2]))); return s, "ok"
    except Exception as x: return s, repr(x)[:300]
if __name__ == "__main__":
    (O / "geo").mkdir(parents=True, exist_ok=True)
    with Pool(int(sys.argv[3]), maxtasksperchild=40) as p:
        for i, (s, r) in enumerate(p.imap_unordered(one, list(J["jobs"].items()))):
            if r not in ("ok", "skip") or i % 25 == 0: print(i, s, r, f"{(time.time() - T0) / 60:.1f} min", flush=True)
    print("GLB_DONE", len(list((O / "geo").glob("*.json"))), flush=True)
