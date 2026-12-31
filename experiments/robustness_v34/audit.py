"""audit.py: recomputes the Track B numbers of the manuscript from per-mesh tables. Run in obs/. Prints OK/DIFF per claim."""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = lambda s: pd.read_csv(f"spec/final/{s}/oof_accepted.csv"); O, C, T = R("obs"), R("cadref"), R("truebox"); P = pd.read_csv("spec/posteval_chamfer_tipping.csv").set_index("job_id"); S = pd.read_csv("../blind/side/vh_scores.csv"); bad = 0
for d in (O, C, T): d["cat"] = d.object_id.str.split("_").str[1]; d["ps"] = (d.com_err_pct_L < 5) & (d.spd3_le_dist < .25); d["psr"] = (d.com_err_pct_L < 5) & (d.spd3_le_dist_raw < .25); d["ls"] = np.where(d.spd3_le_dist.notna(), np.minimum(1, np.maximum(d.com_err_pct_L / 5, d.spd3_le_dist / .25)), 1.)
def ck(n, said, got, dec=None):
    global bad
    dec = dec if dec is not None else (len(str(said).split(".")[1]) if "." in str(said) else 0); ok = abs(float(got) - float(said)) <= .5000001 * 10 ** -dec; bad += not ok; print("OK  " if ok else "DIFF", n, "| text", said, "| data", round(float(got), 5))
ck("n meshes", 539, len(O)); ck("watertight", 450, O.watertight.sum())
for n, d, v in (("obs", O, (99, 5, 48, 18)), ("ref", T, (109, 93, 123, 86)), ("mixed", C, (99, 5, 59, 18))):
    A = d[d.accepted]; [ck(f"{n} {k}", a, b) for k, a, b in zip(("pass", "pass full", "accepted", "accepted pass"), v, (d.ps.sum(), d.psr.sum(), len(A), A.ps.sum()))]; ck(n + " loss col", 0, np.abs(d.ls - d.inertial_loss).max(), 6)
ck("obs all loss", "0.891", O.ls.mean()); ck("ref all loss", "0.840", T.ls.mean()); ck("obs acc loss", "0.812", O[O.accepted].ls.mean()); ck("ref acc loss", "0.407", T[T.accepted].ls.mean()); ck("mix acc loss", "0.831", C[C.accepted].ls.mean()); ck("obs risk", "0.072", (O.ls * O.accepted).mean()); ck("cov obs", "8.9", 100 * O.accepted.mean()); ck("cov ref", "22.8", 100 * T.accepted.mean())
for n, d, v in (("obs", O, "0.751"), ("ref", T, "0.942"), ("mix", C, "0.825")): ck(n + " AUROC(composite_fail)", v, roc_auc_score(d.composite_fail, d.score)); print("     composite_fail==~pass:", (d.composite_fail.astype(bool) == ~d.ps).mean(), "AUROC(~pass)", round(roc_auc_score(~d.ps, d.score), 4))
W = O[O.watertight]; ck("AUROC watertight", "0.693", roc_auc_score(W.composite_fail, W.score)); a = O[O.accepted].paradigm.value_counts(); ck("acc NeuS", 27, a["NeuS-facto"]); ck("acc VH", 21, a["VH-v4"]); ck("ref accepted tools", 83, (T.accepted & (T.cat == "tool")).sum()); ck("ref accepted tools pass", 83, (T.accepted & (T.cat == "tool") & T.ps).sum())
for c, v in (("tool", 79), ("shell", 11), ("multi", 9)): ck("pass " + c, v, (O.ps & (O.cat == c)).sum())
V, N = O[O.paradigm == "VH-v4"], O[O.paradigm == "NeuS-facto"]; VT, NT = T[T.paradigm == "VH-v4"], T[T.paradigm == "NeuS-facto"]; m = lambda d: d.volume_ratio.median()
for n, v, d in (("VH vol cad", "1.12", VT), ("VH vol img", "2.40", V), ("NeuS vol cad", "1.14", NT), ("NeuS vol img", "2.26", N), ("tools cad", "0.98", VT[VT.cat == "tool"]), ("tools img", "1.76", V[V.cat == "tool"]), ("shell img", "7.16", V[V.cat == "shell"]), ("shell cad", "6.30", VT[VT.cat == "shell"]), ("multi NeuS", "1.18", N[N.cat == "multi"])): ck(n, v, m(d))
ck("multi NeuS com med", "14.3", N[N.cat == "multi"].com_err_pct_L.median()); g = O[O.paradigm.isin(["VH-v4", "NeuS-facto"])]
ck("VH iou>=.9", 90, (V.iou >= .9).sum()); ck("NeuS iou>=.9", 170, (N.iou >= .9).sum()); h = g[g.iou >= .9]; ck("iou>=.9 pass", 89, h.ps.sum()); ck("iou>=.9 vol>2", 142, (h.volume_ratio > 2).sum())
tab = {("VH-v4", "T"): "1.09 7.57 29.2 0.438 1.289 0.041 17 0.689", ("VH-v4", "O"): "2.14 7.75 30.0 0.460 1.653 0.041 14 0.823", ("NeuS-facto", "T"): "1.14 7.37 28.4 0.411 1.219 0.044 57 0.676", ("NeuS-facto", "O"): "2.39 7.37 28.5 0.422 1.634 0.042 54 0.758", ("2DGS-Closed", "T"): "3.73 16.40 59.8 1.647 3.424 0.048 0 1.000", ("2DGS-Closed", "O"): "3.11 17.05 62.2 1.748 3.166 0.050 0 1.000"}
row = lambda d: [d.volume_ratio.median(), d.com_err_pct_L.mean(), 100 * d.com_err_norm_rg.mean(), d.spd3_le_dist.mean(), d.spd3_le_dist_raw.mean(), d.grasp_torque_err_nm.mean(), d.ps.sum(), d.ls.mean()]
for (p, b), s in tab.items():
    d = dict(T=T, O=O)[b]; d = d[(d.paradigm == p) & (d.views == 30)]
    for k, x, y in zip(("vol", "com", "rg", "dle", "dle full", "torque", "pass", "loss"), s.split(), row(d)): ck(f"Tab {p} {b} {k}", x, y)
for n, d, s in (("ref", T, "1.02 6.15 25.3 0.324 0.370 0.073 57 0.415"), ("img", O, "3.79 8.91 36.4 0.591 1.954 0.124 7 0.872")):
    d = d[d.accepted & (d.views == 30)]; print("     n accepted 30v", n, len(d))
    for k, x, y in zip(("vol", "com", "rg", "dle", "dle full", "torque", "pass", "loss"), s.split(), row(d)): ck(f"Tab acc {n} {k}", x, y)
q = O[O.views == 30].set_index("job_id").join(P[["chamfer_mm", "tipping_abs_margin_err_mm"]])
for p, c, t, f in (("VH-v4", "1.96", "3.34", "6.8"), ("NeuS-facto", "2.10", "3.31", "15.8"), ("2DGS-Closed", "17.47", "4.75", "53.3")): d = q[q.paradigm == p]; ck(p + " chamfer", c, d.chamfer_mm.mean()); ck(p + " tipping", t, d.tipping_abs_margin_err_mm.mean()); ck(p + " fsvr", f, 100 * d.fsvr.mean())
ck("MASt3R chamfer", "126.98", q[q.paradigm.str.contains("DUSt|MASt")].chamfer_mm.mean()); ck("MASt3R fsvr", "66.3", 100 * q[q.paradigm.str.contains("DUSt|MASt")].fsvr.mean())
for p, a, b in (("2DGS-Closed", "19.92", "17.05"), ("NeuS-facto", "7.45", "7.37"), ("VH-v4", "7.69", "7.75")):
    for v, x in ((12, a), (30, b)): ck(f"A3 {p} {v}", x, O[(O.paradigm == p) & (O.views == v)].com_err_pct_L.mean())
for k, d, lo, hi in (("obs", "obs", "0.773", "0.832"), ("ref", "truebox", "0.311", "0.478")): f = pd.read_csv(f"spec/final/{d}/fold_seed_spread.csv").mean_loss_accepted; ck(k + " fold min", lo, f.min()); ck(k + " fold max", hi, f.max())
for a, s in dict(silhouette="2.40 0.45 5.8 28 1", C45="2.40 0.45 5.8 28 1", table="1.67 0.49 6.2 29 10", E10="1.68 0.47 5.3 30 7", L1="1.17 0.46 5.6 34 30", L4="1.07 0.48 5.5 34 27", **{"true box": "1.12 0.51 5.5 34 32"}).items():
    d = S[S.arm == a]; [ck(f"side {a} {k}", x, y) for k, x, y in zip(("vol", "dle", "com", "unit", "full"), s.split(), (d.vol_ratio.median(), d.specific.median(), d.com_pct.median(), (d.loss < 1).sum(), (d.loss_raw < 1).sum()))]
L = S[S.arm == "L4"]; ck("L4 shell vol", "6.65", L[L["cat"].isin(["shell"]) | L.object_id.str.contains("_shell_")].vol_ratio.median()); ck("L4 multi com", "15.2", L[L.object_id.str.contains("_multi_")].com_pct.median()); ck("L4 tools pass", 30, (L[L.object_id.str.contains("_tool_")].loss < 1).sum())
A = pd.read_csv("spec/final/obs/a1_summary.csv"); print(A[["config", "empirical_selective_risk", "coverage", "auroc", "aurc", "oracle_aurc"]].round(4).to_string()); print("A5", json.load(open("spec/final/a5/a5_summary.json")) if True else ""); print("TOTAL DIFF", bad)
