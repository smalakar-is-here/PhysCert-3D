"""Pose-refined (uncalibrated) MASt3R on Track B, 30 views, seed 42.
MASt3R estimates poses AND focals. Known cameras are used once, for one global Sim(3) (7 numbers) that
places the finished points in the metric frame for scoring. SPR orientation uses the estimated, aligned cameras."""
import csv, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
P = Path("/home/suza/physcert3d_paper2"); W = Path("/tmp/physcert3d_env/posefree")
sys.path[:0] = [str(W / "src"), str(P / "scripts")]
import physcert3d.paradigms.runner_neus_and_dust3r as R
assert str(R.__file__).startswith(str(W)), R.__file__
import run_probe_10min as rp
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
out = W / sys.argv[1]; out.mkdir(exist_ok=True); gen = TrackBCADGenerator()
ids = sys.argv[2:] or [o.object_id for o in gen.build_all()]; f = out / "posefree_metrics.jsonl"
done = {json.loads(l)["object_id"] for l in f.read_text().splitlines()} if f.exists() else set(); bad = []
for i, oid in enumerate(ids, 1):
    if oid in done: continue
    try:
        cad = gen.build_object(oid); jd = out / "jobs" / f"TrackB_{oid}_DUSt3R-PoseRefined_30v_s42"; jd.mkdir(parents=True, exist_ok=True)
        scene, _ = rp._load_rendered_scene_and_views(renders_dir=P / "data/track_b_renders", obj_id=oid, cad_obj=cad, preferred_views=30)
        t = time.time()
        rec = R.run_dust3r_mast3r(scene=scene, output_dir=jd, config=R.Dust3rMast3rConfig(pose_mode="pose_free", model_variant="mast3r"),
                                  pose_mode="pose_free", model_variant="mast3r", dry_run=False, device="cuda", seed=42)
        row = rp._evaluate_reconstructed_mesh(obj_id=oid, category=cad.category, paradigm="DUSt3R-PoseRefined", verts=np.asarray(rec.vertices, float),
              faces=np.asarray(rec.faces, np.int64), cad_obj=cad, wall_time_s=float(rec.wall_time_sec), execution_mode="live_gpu", data_provenance="live_gpu", measured_fsvr=None, seed=42)
        row.pop("z_vec", None); row.update(job_id=jd.name, track="B", views=30, seed=42, **rec.diagnostics["sim3"])
        with open(f, "a") as h: h.write(json.dumps(row, default=float) + "\n")
        print(f"[{i}/{len(ids)}] {oid} {time.time()-t:.0f}s wt={row['watertight']} com%={row['com_err_pct_L']} vol={row['volume_ratio']} {rec.diagnostics['sim3']}", flush=True)
    except Exception as e:
        bad.append((oid, repr(e))); traceback.print_exc(); print(f"[{i}/{len(ids)}] {oid} FAILED {e!r}", flush=True)
(out / "failures.json").write_text(json.dumps(bad, indent=1)); print("POSEFREE_DONE failures", bad, flush=True)
