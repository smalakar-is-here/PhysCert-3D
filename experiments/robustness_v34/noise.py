"""noise.py: does the side-view result survive imperfect masks and poses, and a finer grid? Run in ~/physcert3d_paper2/blind.
STATUS: robustness test, planned after the clean side-view results were known. RULES, FIXED 2026-12-24 BEFORE ANY RESULT OF THIS TEST:
 1. Same hull code, views, evaluator and seed as sideview.py. Arms: base (12/30 views from above), L1, L4, C45. 45 objects x 2 rigs.
 2. Conditions, applied to every training view of every arm (the images themselves do not change):
      E1, E2 / D1, D2   mask eroded / dilated by 1, 2 px (3x3 square)
      J1                mask outline moved by smooth random offsets, sd 1 px, correlation length 8 px
      R05, R10, R20     each camera rotated about its own centre by a random rotation vector, sd .05, .1, .2 deg per axis (.6, 1.2, 2.5 px)
      R10D2             R10 with masks dilated by 2 px (a simple remedy: dilate by about twice the pose error)
      V128              clean inputs, 128^3 grid instead of 64^3
    A view shared by several arms gets the same noise in each. The search box is recomputed from the noisy masks and poses.
 3. A job that fails (empty mask, empty box, no mesh, undefined tensor) counts as not passing (loss 1).
 4. Score: CoM <= 5% L and d_LE <= .25 on unit-mass inertia (primary); full tensor beside it.
 5. TEST, per condition: L4 against base, one-sided Wilcoxon over 45 objects (mean loss of the two rigs), Holm over the ten conditions.
    The side-view result "holds" in a condition if L4 passes more often than base AND Holm p < .05. Also reported: L4 against C45, all medians.
 6. Everything is reported whichever way it goes; no condition is added, dropped or changed afterwards.
 7. Check before use: clean base/L4 jobs of 5 objects must reproduce the stored results."""
import sys, json, time, zlib; from pathlib import Path; from multiprocessing import Pool
import numpy as np
from scipy import ndimage as ni
from scipy.spatial.transform import Rotation as Ro
H = Path(__file__).resolve().parent; OUT = H / "noise"; ARMS = dict(base=0, L1=1, L4=4, C45=4); COND = ["E1", "E2", "D1", "D2", "J1", "R05", "R10", "R20", "R10D2", "V128"]; SQ = np.ones((3, 3), bool)
def noisy(v, c, key):
    r = np.random.default_rng([zlib.crc32(f"{c[:3]}|{key}|{v.view_id}".encode()), 2027]); m = np.asarray(v.mask) > 0; w = np.array(v.w2c, float)
    if c in ("E1", "E2"): m = ni.binary_erosion(m, SQ, int(c[1]))
    if c in ("D1", "D2"): m = ni.binary_dilation(m, SQ, int(c[1]))
    if c == "R10D2": m = ni.binary_dilation(m, SQ, 2)
    if c == "J1":
        s = ni.distance_transform_edt(m) - ni.distance_transform_edt(~m); s = np.where(s > 0, s - .5, s + .5); g = ni.gaussian_filter(r.standard_normal(m.shape), 8); m = s + g / g.std() > 0
    if c[0] == "R": q = np.eye(4); q[:3, :3] = Ro.from_rotvec(np.radians(int(c[1:3]) / 100) * r.standard_normal(3)).as_matrix(); w = q @ w
    return m.astype(np.uint8), w
def job(a):
    c, arm, o, n = a; import blind_worker as W, make_boxes as MB
    j = f"TrackB_{o}_VH-v4_{n}v_s42"; out = OUT / c / arm; f = out / "rows" / f"{j}.json"
    if f.exists(): return c, arm, json.loads(f.read_text())["status"], None
    (out / "rows").mkdir(parents=True, exist_ok=True); rec = dict(job_id=j, cond=c, arm=arm, object_id=o); t = time.time(); info = {}
    def load(*x, **k):
        s, g = W._load(*x, **k); assert len(s.views) == n + ARMS[arm]
        for v in s.views:
            if v.split == "train": m, w = noisy(v, c, f"{o}|{n}"); object.__setattr__(v, "mask", m); object.__setattr__(v, "w2c", w)
        lo, hi = MB.silhouette_box([v for v in s.views if v.split == "train"]); s.bbox_min, s.bbox_max = lo, hi; info.update(lo=lo.tolist(), hi=hi.tolist()); return s, g
    W.rp._load_rendered_scene_and_views = load; C0 = W.S.__dict__.setdefault("_VH0", W.S.VisualHullV4Config); W.S.VisualHullV4Config = (lambda **k: C0(voxel_resolution=128)) if c == "V128" else C0
    try: rec.update(status="COMPLETED", row=W.S._execute_track_b_or_a_job(job=dict(job_id=j, track="B", object_id=o, paradigm="VH-v4", views=n, seed=42), out_dir=out, renders_dir=H / "data/track_b_renders" if arm == "base" else H / "side/renders" / arm, track_a_dir=Path("data/fydp20"), cad_gen=W.S.TrackBCADGenerator(), device="cpu", cpu_dry_run=False))
    except Exception as e: rec.update(status="FAILED", error=repr(e)[:300])
    rec.update(box=info, seconds=time.time() - t); f.write_text(json.dumps(rec, default=lambda x: x.item() if hasattr(x, "item") else str(x))); return c, arm, rec["status"], rec.get("error")
if __name__ == "__main__":
    sys.argv[1:] = sys.argv[1:] or ["check", "4"]; mode, nw = sys.argv[1], int(sys.argv[2]); obj = sorted(p.name for p in (H / "data/track_b_renders").iterdir() if p.is_dir()); a = sys.argv; sys.argv = [a[0], str(H / "data/track_b_renders"), "unused"]
    J = [("CLEAN", m, o, n) for m in ("base", "L4") for o in obj[::9] for n in (12, 30)] if mode == "check" else [(c, m, o, n) for c in mode.split(",") for m in ARMS for o in obj for n in (12, 30)]
    t = time.time()
    with Pool(nw) as p: R = p.map(job, J, chunksize=1)
    bad = [r for r in R if r[2] != "COMPLETED"]; print("NOISE", mode, len(R), "failed", len(bad), bad[:4], f"{time.time() - t:.0f}s")
