"""ABO-500 bridge. RULES FIXED BEFORE ANY ABO MASS PREDICTION OR SCORE WAS SEEN (2026-12-23).
Data: the 100 scenes of the official `test` split; images and cameras only (no captions, material/thickness hints,
  depth, point clouds or features from the archive). Weights are read only by `score`.
Method: mass = Mode B1 (SAM2.1 + Qwen2.5-VL-7B part densities, Track B prompt and settings unchanged) integrated over
  the solid reconstructed mesh, with the Track B voxelizer and its 0.75% L numerical check. No tuning on any split.
PRIMARY: VH-v4 (64^3, sweep setting; box from silhouettes only), all 100 scenes. ADE, ALDE, APE, MnRE by the project's
  compute_abo500_metrics (clip [0.01, 100] kg); 95% percentile bootstrap over scenes (10,000, seed 42).
  A scene without a prediction is reported, not dropped silently: metrics are then given for the n that remain.
SECONDARY: 2DGS-Closed on its evaluable scenes, with VH-v4 on the same scenes. Reference: constant prediction equal to the
  median weight of the 300 train scenes.
RQ4 on Track B (ABO has no CoM/inertia truth): project's check_abo500_vs_inertia_correlation, unit = object (45), mean over
  its 3 meshes; mass APE and CoM error (% L) from Mode B1, SPD(3) error from the sweep CSV (homogeneous, same meshes).
"""
import json, pickle, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, trimesh, zipfile
from abo_common import load_scene, silhouette_box, SIZE
import mode_b1_stage2 as S2
from physcert3d.physics import mode_b1_vlm as mb
import physcert3d.paradigms.runner_neus_and_dust3r as R
ZIP = Path("../abo500/abo_500.zip"); OUT = Path("out"); ST1, GS = OUT / "vlm", OUT / "2dgs"

def mass(m, st, L):
    vox = float("inf")
    for refine in (1, 2, 4):
        occ, h, org = S2.voxelize(m, S2.RES, refine)
        if not occ.any(): continue
        vox = float(np.linalg.norm(org + (np.argwhere(occ).mean(0) + .5) * h - m.center_mass) / L * 100)
        if vox <= S2.VOX_TOL_PCT: break
    if vox > S2.VOX_TOL_PCT: return {"problem": f"voxel CoM off by {vox:.2f}% L"}
    b = mb.ModeB1VLMEstimator(S2.ReplayMasks(st["masks"]), S2.ReplayVLM(st["obs"]), voxel_resolution=S2.RES, dry_run=False).estimate(st["views"], occupancy_grid=occ, voxel_size=h, origin=org)
    return {"mass_kg": float(b.mass_kg), "volume_m3": float(occ.sum() * h ** 3), "vox_dev_pct_L": vox, "refine": refine, "n_parts": len(b.part_estimates)}

def one(sid):
    f = OUT / "pred" / f"{sid}.json"
    if f.exists(): return json.loads(f.read_text())
    t = time.time(); q = {"scene": sid}
    try:
        K, V = load_scene(zipfile.ZipFile(ZIP), sid); lo, hi = silhouette_box(K, V); L = float(np.linalg.norm(hi - lo)); q["box_m"] = (hi - lo).tolist()
        q["views_touching_border"] = sum(bool(v["mask"][[0, -1]].any() or v["mask"][:, [0, -1]].any()) for v in V)
        cv = [R.CameraView(v["id"], K, v["w2c"], SIZE, SIZE, "train", mask=v["mask"].astype(np.uint8)) for v in V]
        r = R.run_visual_hull_v4(R.SceneInput(sid, cv, lo, hi), config=R.VisualHullV4Config(voxel_resolution=64), device="cpu", seed=42)
        vh = trimesh.Trimesh(r.vertices, r.faces, process=False); vh.export(OUT / "vh" / f"{sid}.ply"); q["vh_watertight"] = bool(r.is_watertight)
        st = pickle.load(open(ST1 / f"{sid}.pkl", "rb")); q["VH-v4"] = mass(vh, st, L)
        if (GS / f"{sid}.ply").exists(): q["2DGS-Closed"] = mass(trimesh.load(GS / f"{sid}.ply", process=False), st, L)
        else: q["2DGS-Closed"] = {"problem": "no mesh"}
    except Exception as e: q["error"] = repr(e)
    q["seconds"] = time.time() - t; f.write_text(json.dumps(q, indent=1)); return q

def score(ids):
    from physcert3d.paradigms.abo500_bridge import compute_abo500_metrics, check_abo500_vs_inertia_correlation
    z = zipfile.ZipFile(ZIP); W = json.loads(z.read("abo_500/filtered_product_weights.json")); sp = json.loads(z.read("abo_500/splits.json")); g = lambda s: W.get(s, W.get(s.split("_")[0]))
    P = {s: json.loads((OUT / "pred" / f"{s}.json").read_text()) for s in ids}; names = ("ade_kg", "alde", "ape", "mnre")
    def met(p, t):
        def f(i): m = compute_abo500_metrics(p[i], t[i]); return [m.ade_kg, m.alde, m.ape_pct / 100, m.mnre]
        rng = np.random.default_rng(42); n = len(p); B = np.array([f(rng.integers(0, n, n)) for _ in range(10_000)]); v = f(np.arange(n))
        return {k: [round(v[j], 4), *np.percentile(B[:, j], [2.5, 97.5]).round(4).tolist()] for j, k in enumerate(names)} | {"n": n, "median_pred_over_true": float(np.median(p / t))}
    ok = {k: [s for s in ids if "mass_kg" in P[s].get(k, {})] for k in ("VH-v4", "2DGS-Closed")}; arr = lambda k, S: (np.array([P[s][k]["mass_kg"] for s in S]), np.array([g(s) for s in S], float)); T = np.array([g(s) for s in ids], float)
    med = float(np.median([g(s) for s in sp["train"]])); both = [s for s in ok["2DGS-Closed"] if s in ok["VH-v4"]]
    out = {"PRIMARY VH-v4": met(*arr("VH-v4", ok["VH-v4"])), "2DGS-Closed": met(*arr("2DGS-Closed", ok["2DGS-Closed"])) if both else None, "VH-v4 on 2DGS scenes": met(*arr("VH-v4", both)) if both else None,
           "constant train median": met(np.full(len(T), med), T) | {"kg": med}, "problems": {s: {k: P[s].get(k) for k in ("error", "VH-v4", "2DGS-Closed") if k in P[s] and "mass_kg" not in (P[s][k] if isinstance(P[s][k], dict) else {})} for s in ids if any("mass_kg" not in P[s].get(k, {}) for k in ok)}}
    d = pd.read_csv("mode_b1_vlm_metrics.csv"); c = pd.read_csv("../blindbox/full_sweep_metrics.csv").set_index("job_id"); d["ape"] = (d.mass_b1_kg.clip(.01, 100) - d.mass_gt_kg).abs() / d.mass_gt_kg * 100; d["spd"] = d.job_id.map(c.spd3_le_dist)
    o = d.groupby("object_id")[["ape", "err_b1_pct_L", "spd"]].mean(); out["RQ4 Track B"] = check_abo500_vs_inertia_correlation(o.ape, o.err_b1_pct_L, o.spd).to_dict() | {"nan_spd": int(o.spd.isna().sum())}
    pd.DataFrame([{"scene": s, "true_kg": g(s), **{k: P[s].get(k, {}).get("mass_kg") for k in ok}} for s in ids]).to_csv(OUT / "abo500_predictions.csv", index=False)
    (OUT / "abo500_summary.json").write_text(json.dumps(out, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))); print((OUT / "abo500_summary.json").read_text())

if __name__ == "__main__":
    for x in ("pred", "vh"): (OUT / x).mkdir(parents=True, exist_ok=True)
    ids = json.loads(zipfile.ZipFile(ZIP).read("abo_500/splits.json"))["test"]
    if sys.argv[1] == "score": score(ids)
    else:
        todo = ids if sys.argv[2:] == [] else sys.argv[2:]
        with Pool(6) as p:
            for q in p.imap_unordered(one, todo): print({k: v for k, v in q.items() if k not in ("VH-v4", "2DGS-Closed")}, {k: ("problem" in q.get(k, {"problem": 1})) for k in ("VH-v4", "2DGS-Closed")}, flush=True)
        print("PRED_DONE", flush=True)
