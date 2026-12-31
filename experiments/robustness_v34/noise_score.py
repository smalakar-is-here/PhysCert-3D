"""noise_score.py <folder with <COND>.csv>: scores noise.py by its fixed rules. Clean rows come from side/vh_scores.csv."""
import sys, json; from pathlib import Path; import numpy as np, pandas as pd; from scipy.stats import wilcoxon
D = Path(sys.argv[1]); C = ["E1", "E2", "D1", "D2", "J1", "R05", "R10", "R20", "R10D2", "V128"]; A = ["base", "L1", "L4", "C45"]; L = []
s = pd.read_csv("side/vh_scores.csv"); s = s[s.arm.isin(["silhouette", "L1", "L4", "C45"])].copy(); s["arm"] = s.arm.replace({"silhouette": "base"}); L.append(s[["arm", "job_id", "object_id", "raw", "specific", "com_pct", "vol_ratio"]].assign(cond="clean"))
for c in C:
    f = D / f"{c}.csv"
    if not f.exists(): print("MISSING", c); continue
    d = pd.read_csv(f); d[["arm", "job_id"]] = d.job_id.str.split("|", expand=True); assert len(d) == 360 and not d.duplicated(["arm", "job_id"]).any(), (c, len(d)); L.append(d[["arm", "job_id", "object_id", "raw", "specific", "com_pct", "vol_ratio"]].assign(cond=c))
D_ = pd.concat(L, ignore_index=True); f = lambda e: np.minimum(1, np.maximum(D_.com_pct / 5, e / .25)).fillna(1); D_["loss"], D_["loss_raw"] = f(D_.specific), f(D_.raw); D_["cat"] = D_.object_id.str.split("_").str[1]; D_["ok"] = D_.loss < 1; D_["okr"] = D_.loss_raw < 1; D_["fail"] = D_.vol_ratio.isna()
T = D_.groupby(["cond", "arm"]).agg(n=("ok", "size"), failed=("fail", "sum"), passed=("ok", "sum"), full=("okr", "sum"), vol=("vol_ratio", "median"), d=("specific", "median"), com=("com_pct", "median")).round(3); T["tools"] = D_[D_.cat == "tool"].groupby(["cond", "arm"]).ok.sum(); T["tool_vol"] = D_[D_.cat == "tool"].groupby(["cond", "arm"]).vol_ratio.median().round(3)
P = []
for c in [x for x in C if x in set(D_.cond)]:
    q = D_[D_.cond == c].groupby(["arm", "object_id"]).loss.mean().unstack(0); w = lambda a, b: 1. if (q[a] == q[b]).all() else float(wilcoxon(q[a], q[b], alternative="less").pvalue)
    P.append(dict(cond=c, L4=int(T.passed[c, "L4"]), base=int(T.passed[c, "base"]), C45=int(T.passed[c, "C45"]), p=w("L4", "base"), p_c45=w("L4", "C45")))
P = pd.DataFrame(P).sort_values("p").reset_index(drop=True); m = len(P); P["holm"] = np.minimum(1, np.maximum.accumulate((m - P.index) * P.p)); P["holds"] = (P.L4 > P.base) & (P.holm < .05)
print(T.reindex(["clean", *C], level=0).reindex(A, level=1).to_string()); print(P.to_string()); D_.to_csv(D / "noise_scores.csv", index=False); T.to_csv(D / "noise_summary.csv"); P.to_csv(D / "noise_tests.csv", index=False)
