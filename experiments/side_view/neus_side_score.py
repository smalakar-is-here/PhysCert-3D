"""neus_side_score.py: scores the NeuS side-view arms with rules 3 and 4 of sideview.py, on the 12-view rig, seed 42.
Written 2026-12-24 while jobs were still running and before any arm was scored. Same loss, tolerances and tests as side_score.py.
Baseline: the 45 NeuS 12-view seed-42 meshes with silhouette boxes; also the same 45 with the CAD box, as published.
PRIMARY: L4 passes of 45 beside baseline and C45; one-sided Wilcoxon over 45 objects, L4 < baseline and L4 < C45. Failed jobs have loss 1.
Runs only when every one of the 90 jobs is present. Run in ~/physcert3d_paper2/obs."""
import json, subprocess, sys; from pathlib import Path; import numpy as np, pandas as pd; from scipy.stats import wilcoxon
B = Path("../blind/side/neus"); Q = "NeuS-facto_12v_s42"; R = []
for a in ("L4", "C45"):
    for p in sorted((B / a / "rows").glob("*.json")):
        q = json.loads(p.read_text()); j = q["job_id"]; f = list((B / a).glob(f"**/jobs/{j}/*.ply")); w = q.get("row", {}); assert j.endswith(Q)
        assert len(f) == (q["status"] == "COMPLETED"), (a, j, len(f)); R.append(dict(arm=a, job_id=j, object_id=j[7:].split("_NeuS")[0], gpu=q.get("gpu"), status=q["status"], mesh=str(f[0]) if f else "", raw_row=w.get("spd3_le_dist"), wt=w.get("watertight")))
L = pd.DataFrame(R); n = L.groupby("arm").job_id.nunique().to_dict(); print(n, L.status.value_counts().to_dict(), L.gpu.value_counts().to_dict())
if "--partial-check" in sys.argv: sys.exit()
assert n == dict(L4=45, C45=45) and len(L) == 90; S = []
for a, g in L.groupby("arm"):
    i, o = f"/tmp/pc3d_neus_{a}.csv", f"/tmp/pc3d_neus_{a}_out.csv"; g[g.mesh != ""][["job_id", "object_id", "mesh"]].to_csv(i, index=False); subprocess.run([sys.executable, "specific_inertia.py", i, o, "2"], check=True, stdout=subprocess.DEVNULL)
    S.append(g.merge(pd.read_csv(o).drop(columns=["object_id", "status"]), on="job_id", how="left"))
D = pd.concat(S); print("max |raw - stored|", np.nanmax(np.abs(D.raw - D.raw_row.astype(float))), "watertight", D.groupby("arm").wt.sum().to_dict())
O = pd.read_csv("spec/new_out.csv"); O = O[O.job_id.str.endswith(Q)].assign(arm="silhouette"); C = pd.read_csv("spec/final/full_sweep_metrics_truebox.csv"); C = C[C.job_id.str.endswith(Q)]
C = pd.DataFrame(dict(arm="true box", job_id=C.job_id, object_id=C.object_id, raw=C.spd3_le_dist_raw, specific=C.spd3_le_dist, com_pct=C.com_err_pct_L, vol_ratio=C.volume_ratio)); assert len(O) == len(C) == 45
D = pd.concat([D, O, C]).reset_index(drop=True); D["loss"] = np.minimum(1, np.maximum(D.com_pct / 5, D.specific / .25)).fillna(1); D["loss_raw"] = np.minimum(1, np.maximum(D.com_pct / 5, D.raw / .25)).fillna(1); D["cat"] = D.object_id.str.split("_").str[1]
ag = lambda g: g.agg(n=("loss", "size"), both=("loss", lambda x: int((x < 1).sum())), both_raw=("loss_raw", lambda x: int((x < 1).sum())), loss=("loss", "mean"), vol=("vol_ratio", "median"), d=("specific", "median"), com=("com_pct", "median")).round(4)
P = D.pivot(index="object_id", columns="arm", values="loss"); V = D.assign(v=np.abs(np.log(D.vol_ratio))).pivot(index="object_id", columns="arm", values="v"); assert len(P) == 45 and not P.isna().any().any()
def w(X, a, b):
    X = X.dropna(); return dict(n=len(X), better=int((X[a] < X[b] - 1e-12).sum()), worse=int((X[a] > X[b] + 1e-12).sum()), p=float(wilcoxon(X[a], X[b], alternative="less").pvalue))
K = ag(D.groupby("arm")); r = dict(arms=K.to_dict("index"), loss_tests={f"L4<{b}": w(P, "L4", b) for b in ("silhouette", "C45", "true box")}, volume_tests={f"L4<{b}": w(V, "L4", b) for b in ("silhouette", "C45", "true box")})
X = ag(D.groupby(["arm", "cat"])); r["by_category"] = {"|".join(k): v for k, v in X.to_dict("index").items()}; r["passes_changed_vs_silhouette"] = {a: dict(gained=sorted(P.index[(P[a] < 1) & (P.silhouette >= 1)]), lost=sorted(P.index[(P[a] >= 1) & (P.silhouette < 1)])) for a in ("L4", "C45")}
D.drop(columns=["mesh"]).to_csv(B / "neus_side_scores.csv", index=False); (B / "neus_side_score.json").write_text(json.dumps(r, indent=1)); print(K.to_string()); print(X.to_string()); print(json.dumps({k: r[k] for k in ("loss_tests", "volume_tests", "passes_changed_vs_silhouette")}, indent=0))
