"""Track B sweep jobs with a SILHOUETTE-ONLY box instead of the ground-truth CAD box. Sweep code is unmodified; this
wrapper replaces two inputs: (1) scene.bbox_min/max -> exact bounds of the intersection of the convexified TRAIN
silhouette cones (6 LPs), padded 2% per side, precomputed by make_boxes.py in boxes.json; used by VH, NeuS and, for 2DGS, by init points and extraction box;
(2) 2DGS d_min -> max(smallest side of that box, 0.01 m), the sweep's rule without the true size.
Metrics, seeds, views, settings: as in the sweep. Workers share a queue through atomic claim directories."""
import argparse, ctypes, json, os, platform, sys, time
from pathlib import Path
REPO = Path(os.environ["PC3D_REPO"]); sys.path[:0] = [str(REPO / "phase3_tools"), str(REPO / "scripts"), str(REPO / "src")]
if os.environ.get("PC3D_BLOCKING_SYNC"):   # wait for the GPU without spinning the CPU; no effect on results
    c = ctypes.CDLL("libcuda.so.1"); d = ctypes.c_int(); assert c.cuInit(0) == 0 and c.cuDeviceGet(ctypes.byref(d), 0) == 0; print("blocking sync", c.cuDevicePrimaryCtxSetFlags_v2(d, 4), flush=True)
os.chdir(REPO)
import numpy as np
import run_full_sweep_h200 as S, run_probe_10min as rp
BOX = {}

BOXES = json.loads((Path(__file__).parent / "boxes.json").read_text())

_load, _cfg = rp._load_rendered_scene_and_views, S.Runner2DGSConfig
def load(*a, **k):
    scene, gs = _load(*a, **k); gt = np.concatenate([scene.bbox_min, scene.bbox_max]); n = len(scene.views); q = BOXES[f"{scene.scene_id}|{n}"]; lo, hi = np.array(q["lo"]), np.array(q["hi"]); assert q["n_train"] == sum(v.split == "train" for v in scene.views)
    assert (lo <= gt[:3] + 1e-9).all() and (hi >= gt[3:] - 1e-9).all(), "silhouette box must contain the object"   # check only
    scene.bbox_min, scene.bbox_max = lo, hi; BOX.update(lo=lo.tolist(), hi=hi.tolist(), gt=gt.tolist(), n_train=sum(v.split == "train" for v in scene.views)); return scene, gs
def cfg(**k):
    e = k.get("extraction_bbox"); assert e is not None; k["d_min"] = max(float(np.min(np.subtract(e[1], e[0]))), 0.01); BOX["d_min"] = k["d_min"]; return _cfg(**k)
rp._load_rendered_scene_and_views, S.Runner2DGSConfig = load, cfg

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs-file", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--budget-min", type=float, default=1e9); a = ap.parse_args()
    t0 = time.time(); root = Path(a.out); (root / "claims").mkdir(parents=True, exist_ok=True); out = root / a.tag; out.mkdir(exist_ok=True)
    m = S.build_sweep_manifest(out, ["B"], [], [42, 100, 2027], device="cuda", resume=False, cad_dir=Path("data/track_b_cad_suite")); by = {j["job_id"]: j for j in m["jobs"]}; gen = S.TrackBCADGenerator()
    import torch; gpu = torch.cuda.get_device_name(0); (out / "provenance.json").write_text(json.dumps({"gpu": gpu, "torch": torch.__version__, "python": platform.python_version(), "tag": a.tag}))
    for jid in Path(a.jobs_file).read_text().split():
        if (time.time() - t0) / 60 > a.budget_min: print("BUDGET_REACHED", flush=True); break
        try: (root / "claims" / jid).mkdir()
        except FileExistsError: continue
        t = time.time(); BOX.clear(); rec = {"job_id": jid, "gpu": gpu}
        try:
            row = S._execute_track_b_or_a_job(job=by[jid], out_dir=out, renders_dir=Path("data/track_b_renders"), track_a_dir=Path("data/fydp20"), cad_gen=gen, device="cuda", cpu_dry_run=False); rec.update(status="COMPLETED", row=row)
        except Exception as e:
            import traceback; traceback.print_exc(); rec.update(status="FAILED", error=repr(e)); torch.cuda.empty_cache()
        rec.update(box=dict(BOX), seconds=time.time() - t); (root / "rows").mkdir(exist_ok=True); tmp = root / "rows" / f".{jid}.tmp"; tmp.write_text(json.dumps(rec, default=lambda x: x.item() if hasattr(x, "item") else str(x))); tmp.rename(root / "rows" / f"{jid}.json")
        r = rec.get("row", {}); print(f"BLIND {rec['status']} {jid} {rec['seconds']:.0f}s com%={r.get('com_err_pct_L')} vol={r.get('volume_ratio')} wt={r.get('watertight')} {rec.get('error','')}", flush=True)
    print("BLIND_WORKER_DONE", flush=True)
if __name__ == "__main__": main()
