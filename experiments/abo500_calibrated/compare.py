"""compare.py: final comparison of candidates on the 400 development scenes (AMENDMENT_3 and 4), written before the remaining scores were seen.
All candidates use the same 3 repeats of 5 grouped folds. Candidates: every model of cv_pred_*.npz, DimMix, the plain head, and the mean log prediction of DimMix and the best cv model.
Selection: lowest mean ALDE. Claim test: one-sided Wilcoxon on per-scene absolute log error (mean over repeats), DimMix against plain and solid, Holm corrected."""
import sys, glob, json; import numpy as np, pandas as pd; from pathlib import Path; from scipy.stats import wilcoxon; import model_select2 as M
D = Path(sys.argv[1] if len(sys.argv) > 1 else "oof"); R = 3; N = {v: np.stack([np.load(D / f"oof_{v}_{r}.npy") for r in range(R)]) for v in ("dimmix", "plain", "solid", "norender", "nosize", "nophoto") if all((D / f"oof_{v}_{r}.npy").exists() for r in range(R))}; C = {}
for f in sorted(glob.glob("cv_pred_*.npz")):
    z = np.load(f); Y = z["y"]; [C.setdefault(k, (z[k][:R], Path(f).stem[8:])) for k in z.files if k != "y"]
S = lambda p: {k: float(np.mean([M.met(p[r], Y)[k] for r in range(R)])) for k in ("ade", "alde", "ape", "mnre")}; best = min(C, key=lambda k: S(C[k][0])["alde"]); K = {k: v[0] for k, v in C.items()} | {f"net:{v}": N[v] for v in N if v in ("dimmix", "plain")}
if "dimmix" in N: K["mean2:dimmix+" + best] = (N["dimmix"] + C[best][0]) / 2
T = pd.DataFrame({k: S(p) for k, p in K.items()} | {f"ablation:{v}": S(N[v]) for v in N if v not in ("dimmix", "plain")}).T.sort_values("alde"); print(T.head(14).round(4).to_string()); print(T[T.index.str.startswith("ablation")].round(4).to_string()); T.to_csv("compare.csv"); sel = T[~T.index.str.startswith("ablation")].index[0]
e = lambda p: np.abs(np.clip(p, np.log(.01), np.log(100)) - Y).mean(0); O = dict(selected=sel, best_cv_model=best, flags=C[best][1])
if {"dimmix", "plain", "solid"} <= set(N):
    p = {v: float(wilcoxon(e(N["dimmix"]), e(N[v]), alternative="less").pvalue) for v in ("plain", "solid")}; a, b = sorted(p, key=p.get); h = {a: min(1, 2 * p[a])}; h[b] = max(h[a], p[b]); lower = all(S(N["dimmix"])["alde"] < S(N[v])["alde"] for v in p); O |= dict(p_raw=p, p_holm=h, claim_dimmix_helps=bool(lower and max(h.values()) < .05))
    rng = np.random.default_rng(42); d = {v: e(N["dimmix"]) - e(N[v]) for v in N if v != "dimmix"}; I = rng.integers(0, len(Y), (10000, len(Y))); O["alde_difference_95ci"] = {v: [round(float(x), 4) for x in (d[v].mean(), *np.percentile(d[v][I].mean(1), [2.5, 97.5]))] for v in d}
print(json.dumps(O, indent=1)); json.dump(O, open("compare.json", "w"), indent=1)
