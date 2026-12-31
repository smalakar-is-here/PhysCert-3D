"""feat_geo.py: hull geometry and six cropped views for all 500 ABO scenes. Images and cameras only; weights are never opened here."""
import json, sys, time, zipfile; from multiprocessing import Pool; from pathlib import Path; import numpy as np, trimesh; from PIL import Image
sys.path.insert(0, "../abo_run"); from abo_common import load_scene, silhouette_box, SIZE
import physcert3d.paradigms.runner_neus_and_dust3r as R
Z = "../abo500/abo_500.zip"; O = Path("geo"); V6 = Path("views")
def one(s):
    f = O / f"{s}.json"
    if f.exists(): return s, "skip"
    try:
        t = time.time(); K, v = load_scene(zipfile.ZipFile(Z), s); lo, hi = silhouette_box(K, v)
        dirs = np.array([q["c2w"][:3, 2] for q in v]); pick = [0]
        while len(pick) < 6: d = np.min([1 - dirs @ dirs[i] for i in pick], axis=0); d[pick] = -1; pick.append(int(np.argmax(d)))
        (V6 / s).mkdir(parents=True, exist_ok=True)
        for n, i in enumerate(pick):
            m = v[i]["mask"]; a = v[i]["rgb"].copy(); a[~m] = 255; ys, xs = np.nonzero(m); c = np.array([ys.min() + ys.max(), xs.min() + xs.max()]) / 2; h = max(np.ptp(ys), np.ptp(xs)) / 2 * 1.08 + 2
            Image.fromarray(a).crop((int(c[1] - h), int(c[0] - h), int(c[1] + h), int(c[0] + h))).save(V6 / s / f"{n}.png") if (c - h).min() >= 0 and (c + h).max() <= SIZE else Image.fromarray(a).save(V6 / s / f"{n}.png")
        cv = [R.CameraView(q["id"], K, q["w2c"], SIZE, SIZE, "train", mask=q["mask"].astype(np.uint8)) for q in v]
        r = R.run_visual_hull_v4(R.SceneInput(s, cv, lo, hi), config=R.VisualHullV4Config(voxel_resolution=64), device="cpu", seed=42); m = trimesh.Trimesh(r.vertices, r.faces, process=False)
        e = m.extents; I = np.linalg.eigvalsh(m.moment_inertia / max(m.volume, 1e-12) ** (5 / 3)); C = m.convex_hull
        g = dict(scene=s, vol=float(m.volume), area=float(m.area), hull_vol=float(C.volume), hull_area=float(C.area), ex=float(e[0]), ey=float(e[1]), ez=float(e[2]), i1=float(I[0]), i2=float(I[1]), i3=float(I[2]), euler=int(m.euler_number), wt=bool(r.is_watertight), fill=float(np.mean([q["mask"].mean() for q in v])), cut=int(sum(bool(q["mask"][[0, -1]].any() or q["mask"][:, [0, -1]].any()) for q in v)), sec=time.time() - t)
        f.write_text(json.dumps(g)); return s, "ok"
    except Exception as x: return s, repr(x)
if __name__ == "__main__":
    O.mkdir(exist_ok=True); S = json.loads(zipfile.ZipFile(Z).read("abo_500/splits.json")); ids = S["train"] + S["val"] + S["test"]
    with Pool(5) as p:
        for i, (s, r) in enumerate(p.imap_unordered(one, ids)):
            if r not in ("ok", "skip") or i % 25 == 0: print(i, s, r, flush=True)
    print("GEO_DONE", len(list(O.glob("*.json"))), flush=True)
