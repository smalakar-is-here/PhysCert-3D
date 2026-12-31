"""obs_run.py <workers> <mesh root> [...]: features for every <root>/**/TrackB_<object>_<method>_<30v|12v>_s<seed>/*.ply; one JSON per job in rows/. Skips finished jobs."""
import json, re, sys, time, hashlib; from pathlib import Path; from multiprocessing import Pool; from functools import lru_cache
import numpy as np, trimesh; from obs_features import features, load_views
DATA = Path("../blind/data/track_b_renders"); OUT = Path("rows"); OUT.mkdir(exist_ok=True); SHA = hashlib.sha256(Path("obs_features.py").read_bytes()).hexdigest()
views = lru_cache(2)(lambda o, n: load_views(DATA / o / f"hemisphere_{n}"))
def one(p):
    j = p.parent.name; t = time.time(); o, n = re.match(r"TrackB_(tb_(?:shell|tool|multi)_\d\d_.+?)_(?:VH|NeuS|2DGS|DUSt3R).*_(30|12)v_s\d+$", j).groups(); r = dict(job_id=j, mesh=p.name, mesh_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), code_sha256=SHA)
    try:
        m = trimesh.load(p, process=False, force="mesh"); v, f = np.asarray(m.vertices), np.asarray(m.faces); r.update(status="OK", n_faces=len(f), n_views=int(n), diag=float(np.linalg.norm(v.max(0) - v.min(0))), **features(v, f, views(o, int(n))))
        assert all(np.isfinite(r[k]) for k in ("iou", "solidity_sim", "ar_err", "edge_f1", "fsvr", "sigma_mv"))
    except Exception as e: r.update(status="FAILED", error=repr(e)[:300])
    r["seconds"] = time.time() - t; (OUT / (j + ".json")).write_text(json.dumps(r)); return r
if __name__ == "__main__":
    P = sorted(p for d in sys.argv[2:] for p in Path(d).rglob("TrackB_*/*.ply")); assert len({p.parent.name for p in P}) == len(P), "more than one mesh in a job folder"
    P = [p for p in P if not ((OUT / (p.parent.name + ".json")).exists() and json.loads((OUT / (p.parent.name + ".json")).read_text())["status"] == "OK")]; print(len(P), "to do", flush=True); b = 0
    with Pool(int(sys.argv[1])) as q:
        for i, r in enumerate(q.imap_unordered(one, P), 1):
            b += r["status"] != "OK"
            if i % 15 == 0 or r["status"] != "OK": print(i, r["job_id"], r["status"], r.get("error", ""), f"{r['seconds']:.0f}s", flush=True)
    print("DONE", len(P), "failed", b, flush=True)
