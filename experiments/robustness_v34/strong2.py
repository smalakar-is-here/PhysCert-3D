"""strong2.py: what did the forest of strong.py learn? Run in ~/physcert3d_paper2/obs. STATUS: EXPLORATORY follow-up, written after strong.py showed that a
random forest finds the good meshes where the paper's monotone linear score does not. RULES, FIXED 2026-12-24 BEFORE ANY RESULT OF THIS SCRIPT:
 A. Same folds, calibration, alpha = .15 and split seeds (42; 0-19) as strong.py. Extra scores on the image-only panel:
      S6 ordinary ridge (weights of any sign) on the paper's six features: is the sign constraint or the linearity the problem?
      K1 forest on method + TRUE category (not image-only), K2 forest on method only: how far does knowing the kind of object, or the method, go?
 B. Reference leakage again: S0 and S2 on the reference-assisted panel (truebox) and the mixed panel (cadref).
 C. S3 and S0 restricted to VH and NeuS meshes (the two methods that ever pass): AUROC over all of them and within each stratum (out-of-fold, seed 42).
 D. Leave one stratum out: fit and calibrate S3 on two strata, accept on the third. The objects are then not exchangeable and no guarantee applies;
    this measures how far the learned score depends on having seen the kind of object. Calibration objects 35%, 20 seeds.
 E. Object-level test of accepted against rejected meshes, as for H1 in the paper: permute accepted labels within the out-of-fold panel by object (2,000).
 All results are reported."""
import sys, json, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import strong as S
from sklearn.ensemble import RandomForestRegressor; from sklearn.linear_model import Ridge; from sklearn.model_selection import StratifiedGroupKFold; from sklearn.metrics import roc_auc_score
Z = S.Z; PN = {n: pd.read_csv(f"spec/final/{n}/oof_accepted.csv") for n in ("obs", "truebox", "cadref")}; X = S.X
def panel(n):
    D = PN[n]; m = pd.get_dummies(D.paradigm).to_numpy(float); c = pd.get_dummies(D.category).to_numpy(float); z = D[Z].to_numpy(float)
    return D, dict(S2=z, S6=z, S3=S.E if n == "obs" else None, K1=np.c_[m, c], K2=m), D.inertial_loss.to_numpy(), D.object_id.to_numpy(), D.category.to_numpy(), D.topo_ok.to_numpy(bool)
def fp(s, A, tr, l, o, sd):
    w = S.wt(o[tr])
    if s == "S6": mu, d = A[tr].mean(0), A[tr].std(0) + 1e-9; return Ridge(1.).fit((A[tr] - mu) / d, l[tr], sample_weight=w).predict((A - mu) / d)
    return RandomForestRegressor(500, min_samples_leaf=5, max_features=1 / 3 if s in ("S2", "S3") else 1., random_state=sd, n_jobs=1).fit(A[tr], l[tr], sample_weight=w).predict(A)
def split(dev, o, r): d = np.unique(o[dev]); nc = max(1, min(len(d) - 2, int(round(len(d) * .35)))); C = set(r.permutation(d)[:nc]); m = np.isin(o[dev], list(C)); return dev[m], dev[~m]
def run(a):
    n, s, sd, mode = a; D, F, l, o, c, t = panel(n); acc = np.zeros(len(l), bool); sc = np.full(len(l), np.nan); r = np.random.default_rng(sd)
    if s == "S0":
        import run_ablations_a1_to_a6 as ab
        q = ab.CRCPhysRouteCertifier.nested_object_cv(z=F["S2"], losses=l, object_ids=o, alpha=.15, topo_ok=t, com_errors=D.com_geom_err_pct_L.to_numpy(float) / 100, stratify_labels=c, n_outer_folds=5, n_inner_folds=3, cal_fraction=.35, random_state=sd); acc, sc = np.asarray(q.oof_accepted, bool), np.asarray(q.oof_scores, float)
    else:
        it = StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(F[s], c, groups=o) if mode == "cv" else [(np.nonzero(c != k)[0], np.nonzero(c == k)[0]) for k in np.unique(c)]
        for dev, te in it: cal, tr = split(dev, o, r); p = fp(s, F[s], tr, l, o, sd); sc[te] = p[te]; acc[te] = t[te] & (p[te] < S.crc(p[cal], l[cal], o[cal], t[cal], .15))
    R = dict(panel=n, score=s, seed=sd, mode=mode, accepted=int(acc.sum()), passed=int((l[acc] < 1).sum()), acc_loss=float(l[acc].mean()) if acc.any() else np.nan, risk=float((l * acc).mean()), auroc=float(roc_auc_score(l >= 1, sc)), auroc_label=float(roc_auc_score(D.composite_fail, np.where(t, sc, 9.))))
    for k in np.unique(c): m = acc & (c == k); R[k[:5]] = f"{int((l[m] < 1).sum())}/{int(m.sum())}"; R[k[:5] + "_risk"] = float((l * acc)[c == k].mean())
    if mode == "cv" and n == "obs" and sd == 42:
        g = D.paradigm.isin(["VH-v4", "NeuS-facto"]).to_numpy(); R["auroc_vh_neus"] = float(roc_auc_score(l[g] >= 1, sc[g])); R.update({"in_" + k[:5]: float(roc_auc_score(l[g & (c == k)] >= 1, sc[g & (c == k)])) for k in np.unique(c)})
        if acc.any():
            rr = np.random.default_rng(1); u = np.unique(o); ix = {x: np.nonzero(o == x)[0] for x in u}; ob = l[~acc].mean() - l[acc].mean(); cnt = 0
            for _ in range(2000):
                b = np.zeros(len(l), bool)
                pr = rr.permutation(u)
                for x, y in zip(u, pr): f = acc[ix[y]].mean(); k = ix[x]; b[k] = rr.permutation(len(k)) < round(f * len(k))
                cnt += b.any() and l[~b].mean() - l[b].mean() >= ob
            R["perm_p"] = (cnt + 1) / 2001
    return R
if __name__ == "__main__":
    sd = [42, *range(20)]; J = [("obs", s, k, "cv") for s in ("S0", "S6", "S2", "S3", "K1", "K2") for k in sd] + [(n, s, k, "cv") for n in ("truebox", "cadref") for s in ("S0", "S2") for k in sd] + [("obs", "S3", k, "loso") for k in range(20)]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: R = pd.DataFrame(ex.map(run, J))
    R.to_csv("spec/strong2.csv", index=False); pd.set_option("display.width", 250); q = ["accepted", "passed", "acc_loss", "risk", "auroc", "auroc_label"]
    print(R[R.seed == 42].drop(columns=["seed", "mode"]).round(3).T.to_string()); A = R[R.seed != 42]
    for f in ("median", "min", "max"): print(f); print(A.groupby(["mode", "panel", "score"])[q].agg(f).round(3).to_string())
    print(A[A["mode"] == "loso"][[c for c in R if c[:5] in ("hollo", "multi", "thin_")]].to_string()); print("STRONG2_DONE")
