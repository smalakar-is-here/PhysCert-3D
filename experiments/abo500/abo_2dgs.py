"""ABO-500 2DGS-Closed with the live sweep settings. Differences from Track B: all 30 views train (no per-view test
here); box from silhouettes only; scene scaled to a 0.25 m box diagonal (settings are absolute, tuned to that size),
mesh scaled back; d_min = max(smallest silhouette-box side, 0.01 m) in that frame (Track B rule, no true sizes)."""
import json, shutil, sys, time, traceback
from pathlib import Path
import numpy as np, trimesh, torch
from abo_common import load_scene, silhouette_box, SIZE
from rzip import open_zip
from physcert3d.paradigms.runner_2dgs_gsplat import Runner2DGSConfig, Runner2DGSGsplat, ViewSample
SEED, DIAG = 42, 0.25
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); Z = open_zip(); bad = []
for sid in sys.argv[2:]:
    if (out / f"{sid}.json").exists(): continue
    try:
        t = time.time(); K, V = load_scene(Z, sid); lo, hi = silhouette_box(K, V); s = DIAG / float(np.linalg.norm(hi - lo)); c = (lo + hi) / 2; b0, b1 = (lo - c) * s, (hi - c) * s
        views = []
        for v in V:
            w = v["w2c"].copy(); w[:3, 3] = s * (w[:3, 3] + w[:3, :3] @ c)
            views.append(ViewSample(v["id"], "train", K.copy(), w, SIZE, SIZE, image=v["rgb"].astype(np.float32) / 255, mask=v["mask"].astype(np.float32)))
        jd = out / f"job_{sid}"; torch.cuda.reset_peak_memory_stats()
        cfg = Runner2DGSConfig(object_id=sid, output_dir=str(jd), d_min=max(float((b1 - b0).min()), .01), device="cuda", seed=SEED,
                               closure_modes=("SPR+VisibilityCarving",), extraction_bbox=(tuple(map(float, b0)), tuple(map(float, b1))))
        r = Runner2DGSGsplat(cfg).run(views, init_points=np.random.default_rng(SEED).uniform(b0, b1, size=(10_000, 3)).astype(np.float32))
        e = r.closure_exports.get("SPR+VisibilityCarving"); assert e is not None and e.mesh_path, "no closure"
        m = trimesh.load(e.mesh_path, process=False); m.vertices = np.asarray(m.vertices) / s + c; m.export(out / f"{sid}.ply")
        q = dict(scene=sid, scale=s, box=[lo.tolist(), hi.tolist()], d_min_norm=cfg.d_min, backend=str(e.backend), watertight=bool(m.is_watertight), volume_m3=float(m.volume), faces=len(m.faces),
                 fsvr=None if e.fsvr is None else float(e.fsvr), surfels=int(r.final_num_surfels), seconds=time.time() - t, vram_gb=torch.cuda.max_memory_allocated() / 1e9, tsdf=r.tsdf_config.to_dict())
        (out / f"{sid}.json").write_text(json.dumps(q, indent=1, default=float)); shutil.rmtree(jd, ignore_errors=True)
        print("ABO2DGS", {k: v for k, v in q.items() if k not in ("tsdf", "box")}, flush=True)
    except Exception as ex:
        bad.append((sid, repr(ex))); traceback.print_exc(); print("FAILED", sid, repr(ex), flush=True)
print("ABO2DGS_DONE failures", bad, flush=True); sys.exit(1 if bad else 0)
