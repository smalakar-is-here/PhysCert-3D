"""Live A5 / H3 for Mode B1. RULES FIXED BEFORE ANY 45-OBJECT RESULT WAS SEEN (2026-12-23).

Differences from run_ablation_a5_router_comparison, all removing leakage or mismatch:
  1. Mode A = homogeneous CoM of the reconstructed mesh (original falls back to the TRUE geometric centre).
  2. Router features come from the same mesh row (original takes the first 2DGS row of the object).
  3. Routing is out-of-fold: 5 object-level folds stratified by category; weights fit on 65% and calibrated on
     35% of the remaining objects. The test object is never used (original certifier has seen every object).
Kept: alpha=0.15, beta=0.10, seed 42; rejected meshes fall back to Mode A when scoring all meshes.
  4. (2026-12-23, silhouette-box rerun, fixed before its results) features measured from the input images (obs_features.py) and the
     object length used for routing is the bounding-box diagonal of the reconstructed mesh, not of the CAD. Errors are still scored
     with the true length. The VLM answers of stage 1 are unchanged. The library versions are those of the H200.
Primary H3 (Holm over 4 one-sided paired Wilcoxon tests; unit = object, mean over its meshes, all meshes):
  router < Always-A and router < Always-B1, each for CoM error (% L) and grasp-torque error.
Secondary, descriptive: accepted meshes only, by category, by paradigm; two-sided Always-B1 vs Always-A.
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import run_ablations_a1_to_a6 as ab
from physcert3d.certifier.crc_physroute import CRCPhysRouteCertifier

CSV, D, OUT = map(Path, sys.argv[1:4]); OUT.mkdir(exist_ok=True, parents=True)  # sweep csv, stage-2 csv folder, output folder
ALPHA, BETA, SEED, K = 0.15, 0.10, 42, 5
Z = ["z0_1m_iou", "z1_1m_sol", "z2_ar_err", "z3_1m_edgef1", "z4_fsvr", "z5_sigma_mv"]
cat = ab._build_track_b_catalog(ab.TrackBCADGenerator())
panel = ab._load_live_track_b_panel(CSV, cat).reset_index(drop=True)
b1 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(D / "*.csv"))) if Path(f).stat().st_size > 5], ignore_index=True)
assert b1.job_id.is_unique
b1.to_csv(OUT / "mode_b1_vlm_metrics.csv", index=False)

rng = np.random.default_rng(SEED); fold = {}
for c in sorted(panel.category.unique()):
    for i, o in enumerate(rng.permutation(sorted(panel[panel.category == c].object_id.unique()))): fold[o] = i % K
z, loss, topo = panel[Z].to_numpy(float), panel.inertial_loss.to_numpy(float), panel.topo_ok.to_numpy(bool)
ce = panel.com_geom_err_pct_L.to_numpy(float) / 100
certs = {}
for k in range(K):
    rest = rng.permutation(sorted(o for o in fold if fold[o] != k)); tr = set(rest[:int(round(.65 * len(rest)))]); ca = set(rest) - tr
    t, c = panel.object_id.isin(tr).to_numpy(), panel.object_id.isin(ca).to_numpy()
    q = CRCPhysRouteCertifier(); q.fit_weights(z[t], loss[t]); q.calibrate(z[c], loss[c], alpha=ALPHA, topo_ok_cal=topo[c], com_errors_cal=ce[c]); certs[k] = q
px = panel.set_index("job_id"); rows = []
for _, r in b1.iterrows():
    o = cat[r.object_id]; g = o.physics; L, rg = float(g.bbox_diagonal_m), float(g.r_g_m); gt = np.asarray(g.com_m, float); p = px.loc[r.job_id]
    A, B = (np.array([r[f"c_mode_{m}_{x}"] for x in "xyz"], float) for m in ("a", "b1"))
    rt = certs[fold[r.object_id]].route_inference(z_test=p[Z].to_numpy(float), topo_ok=bool(p.topo_ok), c_mode_a=A, c_mode_b1=B, obj_length=float(p.mesh_diag_m), sigma_vlm=float(r.sigma_vlm), beta=BETA)
    R = np.asarray(rt.c_shrunk, float) if rt.c_shrunk is not None else A
    best = B if np.linalg.norm(B - gt) < np.linalg.norm(A - gt) else A
    poly = ab._support_polygon_2d(np.asarray(o.combined_mesh().vertices, float))
    for name, e in (("Always-Mode-A", A), ("Always-Mode-B1", B), ("CRC-PhysRoute", R), ("Oracle", best)):
        m = ab.compute_com_metrics(e, gt, L=L, r_g=rg)
        rows.append(dict(object_id=r.object_id, category=o.category, paradigm=r.paradigm, job_id=r.job_id, policy=name, decision=str(rt.decision), certified=bool(rt.certified),
            gamma=float(rt.shrinkage_gamma), delta_b1=float(rt.delta_b1), u_geom=float(rt.u_geom), q_vlm=float(rt.q_vlm), sigma_vlm=float(r.sigma_vlm), com_pct_L=float(m.pct_L), com_rg=float(m.gyration_normalized),
            tip_mm=float(ab.compute_static_tipping_margin_error(e, gt, poly).margin_error * 1000), torque_nm=float(ab.compute_antipodal_grasp_torque_error(e, gt, mass_gt=float(g.mass_kg), grasp_midpoint=gt).torque_error_norm)))
d = pd.DataFrame(rows); d.to_csv(OUT / "a5_router_comparison_oof.csv", index=False)
def obj(v, s=d): return s.groupby(["object_id", "policy"])[v].mean().unstack()
tests = {}
for v in ("com_pct_L", "torque_nm"):
    w = obj(v)
    for ref in ("Always-Mode-A", "Always-Mode-B1"):
        t = ab.paired_wilcoxon_contrast(w["CRC-PhysRoute"].to_numpy(), w[ref].to_numpy(), alternative="less"); tests[f"{v}: router < {ref}"] = {k: t[k] for k in ("p_value", "n_pairs", "n_nonzero")}
s = sorted(tests, key=lambda k: np.nan_to_num(tests[k]["p_value"], nan=1.0)); run = 0.0
for i, k in enumerate(s): run = max(run, min(1.0, np.nan_to_num(tests[k]["p_value"], nan=1.0) * (len(s) - i))); tests[k]["holm_p"] = run
one = d[d.policy == "CRC-PhysRoute"]; w = obj("com_pct_L")
S = dict(n_objects=int(d.object_id.nunique()), n_meshes=int(len(one)), decisions=one.decision.value_counts().to_dict(), decisions_by_category=one.groupby(["category", "decision"]).size().rename(str).reset_index().to_dict("records"), primary_H3=tests,
  b1_vs_a_two_sided={v: float(ab.paired_wilcoxon_contrast(obj(v)["Always-Mode-B1"].to_numpy(), obj(v)["Always-Mode-A"].to_numpy(), alternative="two-sided")["p_value"]) for v in ("com_pct_L", "torque_nm")},
  mean_all=d.groupby("policy")[["com_pct_L", "com_rg", "tip_mm", "torque_nm"]].mean().round(4).to_dict(), mean_certified=d[d.certified].groupby("policy")[["com_pct_L", "torque_nm"]].mean().round(4).to_dict(),
  by_category=d.groupby(["category", "policy"]).com_pct_L.mean().unstack().round(3).to_dict("index"), by_paradigm=d.groupby(["paradigm", "policy"]).com_pct_L.mean().unstack().round(3).to_dict("index"),
  b1_better_objects_by_category={c: f"{int((w.loc[g, 'Always-Mode-B1'] < w.loc[g, 'Always-Mode-A']).sum())}/{len(g)}" for c, g in d.groupby("category").object_id.unique().items()}, median_u_geom=float(one.u_geom.median()), median_delta_b1=float(one.delta_b1.median()))
(OUT / "a5_summary.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))
