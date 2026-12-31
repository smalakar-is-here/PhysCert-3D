"""rerun_crc.py <original sweep csv> <out dir> <silbox rows dir> [...] [--codetest]
Rebuilds the Track B sweep table and reruns ablation A1 / H1 with router features measured from the inputs only.
RULES, FIXED 2026-12-23 BEFORE ANY RELATION BETWEEN THE NEW FEATURES AND ANY ERROR WAS LOOKED AT:
 1. VH, NeuS and 2DGS rows come from the silhouette-box rerun. MASt3R rows are kept (it never used the true box). All 539 original
    jobs must be present; a missing or failed job stops the script. Nothing is dropped, nothing is re-weighted.
 2. The six router columns are replaced by obs_features.py (hash below). The CAD-based values stay as <name>_cad.
    A job that left no mesh gets the worst values: iou 0, solidity_sim 0, ar_err 1, edge_f1 0, fsvr 1, sigma_mv 1.
 3. Loss, failure label, topology gate, certifier, folds, seed 42, alpha 0.15 and the fixed 4-gate cut-offs (.72 .85 .22 .65) are unchanged.
    The IoU-only baseline becomes silhouette-IoU-only, because box IoU against the CAD cannot be measured without the CAD.
 4. MAIN result = image-measured features. The same code on the _cad columns (same meshes) is reported beside it, labelled "uses the true CAD".
 5. Reported whichever way it goes: risk averaged over all meshes AND mean loss of accepted meshes, coverage, AUROC, AURC, H1, per method.
 6. Library versions as on the H200 (numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, pandas 2.3.3): fold assignment depends on them.
    Seed 42 stays the main result; the full model is also run with fold seeds 0-19 and the spread is reported.
 7. No feature, threshold or model is changed after seeing the result. Later variants, if any, are labelled post hoc."""
import sys, json, hashlib, contextlib, io; from pathlib import Path
import numpy as np, pandas as pd
import scipy, sklearn; assert (np.__version__, scipy.__version__, sklearn.__version__, pd.__version__) == ("2.2.6", "1.15.3", "1.7.2", "2.3.3")
import run_ablations_a1_to_a6 as ab; from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
SHA = "0700e44dd48009236d8d91d2a474519f18f2f702f53bbe0d88d210ab346fe1fb"; W = dict(iou=0., solidity_sim=0., ar_err=1., edge_f1=0., fsvr=1., sigma_mv=1.); C = list(W)
test = "--codetest" in sys.argv; a = [x for x in sys.argv[1:] if x != "--codetest"]; out = Path(a[1]); out.mkdir(parents=True, exist_ok=True)
old = pd.read_csv(a[0]); old = old[old.track.astype(str) == "B"]; assert len(old) == 539 and old.job_id.is_unique; new = {}
for d in a[2:]:
    for p in Path(d).rglob("*.json"):
        r = json.loads(p.read_text())
        if r.get("status") == "COMPLETED" and r.get("row"): assert p.stem not in new, f"job twice: {p.stem}"; new[p.stem] = r["row"]
rows, miss = [], []
for r in old.to_dict("records"):
    if "DUSt3R" not in r["job_id"]:
        if r["job_id"] not in new: miss.append(r["job_id"]); continue
        q = new[r["job_id"]]; assert q["object_id"] == r["object_id"]; r = {**r, **{k: v for k, v in q.items() if k in r}, "job_id": r["job_id"]}
    r.update({k + "_cad": r[k] for k in C}); f = Path("rows") / (r["job_id"] + ".json"); o = json.loads(f.read_text()) if f.exists() else None
    if o is None: r["obs_status"] = "NO_MESH"; r.update(W)
    else: assert o["status"] == "OK" and o["code_sha256"] == SHA, r["job_id"]; r["obs_status"] = "OK"; r["mesh_diag_m"] = o["diag"]; r.update({k: o[k] for k in C})
    rows.append(r)
if miss and not test: sys.exit(f"{len(miss)} jobs missing, e.g. {miss[:5]}")
df = pd.DataFrame(rows); df.to_csv(out / "full_sweep_metrics_obs.csv", index=False); cad = df.copy(); cad[C] = df[[k + "_cad" for k in C]].to_numpy(); cad.to_csv(out / "full_sweep_metrics_cadref.csv", index=False)
print("rows", len(df), "missing", len(miss), "no mesh", int((df.obs_status != "OK").sum()), df.paradigm.value_counts().to_dict())
g = TrackBCADGenerator(); cat = {o: g.build_object(o) for o in g.list_object_ids()}; res = {}
for n in ("obs", "cadref"):
    d = out / n; d.mkdir(exist_ok=True); panel = ab._load_live_track_b_panel(out / f"full_sweep_metrics_{n}.csv", cat).reset_index(drop=True)
    with contextlib.redirect_stdout(io.StringIO()): s, _, m = ab.run_ablation_a1_conformal_features(panel, d, seed=42, execution_mode="live_gpu", data_provenance="live_gpu_sweep")
    s.to_csv(d / "a1_summary.csv", index=False); res[n] = dict(meta={k: v for k, v in m.items() if isinstance(v, (int, float, str, bool))})
    Z = ["z0_1m_iou", "z1_1m_sol", "z2_ar_err", "z3_1m_edgef1", "z4_fsvr", "z5_sigma_mv"]; t = panel.topo_ok.to_numpy(bool)
    cv = ab.CRCPhysRouteCertifier.nested_object_cv(z=panel[Z].to_numpy(float), losses=panel.inertial_loss.to_numpy(float), object_ids=panel.object_id.to_numpy(), alpha=.15, topo_ok=t, com_errors=panel.com_geom_err_pct_L.to_numpy(float) / 100, stratify_labels=panel.category.to_numpy(), n_outer_folds=5, n_inner_folds=3, cal_fraction=.35, random_state=42)
    panel["accepted"] = np.asarray(cv.oof_accepted, bool); panel["score"] = np.asarray(cv.oof_scores, float); panel.to_csv(d / "oof_accepted.csv", index=False)
    A = panel[panel.accepted]; res[n].update(n_accepted=len(A), risk_all_meshes=float((panel.inertial_loss * panel.accepted).mean()), mean_loss_accepted=float(A.inertial_loss.mean()), mean_loss_all=float(panel.inertial_loss.mean()), accepted_by_method=A.paradigm.value_counts().to_dict())
    if not test: print("=====", n); print(s[["config", "empirical_selective_risk", "coverage", "auroc", "aurc", "oracle_aurc"]].to_string()); print(json.dumps(res[n], indent=1, default=str))
    S = []
    for k in range(0 if not test else 19, 20):
        q = ab.CRCPhysRouteCertifier.nested_object_cv(z=panel[Z].to_numpy(float), losses=panel.inertial_loss.to_numpy(float), object_ids=panel.object_id.to_numpy(), alpha=.15, topo_ok=t, com_errors=panel.com_geom_err_pct_L.to_numpy(float) / 100, stratify_labels=panel.category.to_numpy(), n_outer_folds=5, n_inner_folds=3, cal_fraction=.35, random_state=k)
        c = np.asarray(q.oof_accepted, bool); S.append(dict(seed=k, coverage=c.mean(), risk_all_meshes=(panel.inertial_loss * c).mean(), mean_loss_accepted=panel.inertial_loss[c].mean() if c.any() else np.nan))
    S = pd.DataFrame(S); S.to_csv(d / "fold_seed_spread.csv", index=False); res[n]["fold_seed_spread"] = S.drop(columns="seed").agg(["min", "median", "max"]).to_dict()
    if not test: print(S.drop(columns="seed").describe().round(4).to_string())
(out / "summary.json").write_text(json.dumps(res, indent=1, default=str)); print("FINISHED")
