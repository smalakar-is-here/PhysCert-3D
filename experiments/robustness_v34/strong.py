"""strong.py: would a stronger image-only score have rescued the certifier? Run in ~/physcert3d_paper2/obs with venv_pin.
STATUS: robustness test, planned after the image-only certifier result (48 accepted, 18 pass) was known. RULES, FIXED 2026-12-24 BEFORE ANY RESULT:
 1. Panel, losses, topology gate, object folds, calibration objects, alpha = .15 and the object-level risk control are those of the paper
    (spec/final/obs/oof_accepted.csv, spec_rerun.py). Only the score changes. The paper's own score, rebuilt here, must give the same accepted set.
 2. Scores: S0 monotone ridge on the six features (paper). S1 ridge on 6 + mesh features. S2 random forest on the six. S3 random forest on 6 + mesh
    features (PRIMARY). S4 gradient boosting on 6 + mesh features. Diagnostic only, not image-only: S5 = S3 plus the true object category.
    Mesh features, all from the reconstruction alone: sorted box side ratios (2), V/V_convex, V/V_box, compactness (36 pi V^2)^(1/3)/A,
    principal inertia ratios (2), log(1 + genus), number of views, method (one-hot).
 3. No tuning: forest 500 trees, min_samples_leaf 5, max_features 1/3; boosting 200 trees, depth 2, rate .05, subsample .7; ridge penalty 1 on
    standardised inputs. Same inverse-multiplicity object weights as the paper.
 4. Reported for split seed 42 and as median [min, max] over seeds 0-19: accepted, share of accepted that pass, mean loss of accepted, marginal
    risk, AUROC for loss = 1. A score "rescues" the certifier if the median share of passing meshes among accepted exceeds 1/2 with median coverage >= 5%.
 5. Sensitivity, no selection: S0 and S3 at alpha .10, .15, .20, .25, .30 and tolerances x1/2, x1, x2 (both tolerances together).
 6. Reported whichever way it goes."""
import sys, json, warnings; from concurrent.futures import ProcessPoolExecutor; import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedGroupKFold; from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor; from sklearn.linear_model import Ridge; from sklearn.metrics import roc_auc_score
def feat(p):
    import trimesh
    m = trimesh.load(p, process=False, force="mesh"); e = np.sort(m.extents); V = abs(m.volume); h = m.convex_hull.volume; I = np.sort(np.linalg.eigvalsh(m.moment_inertia))
    return [e[0] / e[2], e[1] / e[2], V / h, V / e.prod(), (36 * np.pi * V * V) ** (1 / 3) / m.area, I[0] / I[2], I[1] / I[2]]
Z = ["z0_1m_iou", "z1_1m_sol", "z2_ar_err", "z3_1m_edgef1", "z4_fsvr", "z5_sigma_mv"]; Dp = pd.read_csv("spec/final/obs/oof_accepted.csv"); F = "/tmp/pc3d_strong_feat.csv"
def base():
    M = pd.read_csv("spec/new.csv").set_index("job_id").mesh.reindex(Dp.job_id)
    with ProcessPoolExecutor(3) as ex: X = np.array(list(ex.map(feat, M, chunksize=8)))
    pd.DataFrame(X).to_csv(F, index=False); print("features", X.shape, "non-finite", int((~np.isfinite(X)).sum()))
if "feat" in sys.argv: base(); sys.exit()
X = np.nan_to_num(pd.read_csv(F).to_numpy(), nan=0., posinf=0., neginf=0.); z = Dp[Z].to_numpy(float); obj = Dp.object_id.to_numpy(); cat = Dp.category.to_numpy(); topo = Dp.topo_ok.to_numpy(bool)
E = np.c_[z, X, np.log1p(Dp.genus.clip(lower=0).fillna(0)), Dp.views, pd.get_dummies(Dp.paradigm).to_numpy(float)]; EC = np.c_[E, pd.get_dummies(cat).to_numpy(float)]
def loss(k): ok = Dp.spd3_le_dist.notna().to_numpy() & topo; return np.where(ok, np.minimum(1, np.maximum(Dp.com_err_pct_L / (5 * k), Dp.spd3_le_dist / (.25 * k))), 1.)
def wt(o): u, i, c = np.unique(o, return_inverse=True, return_counts=True); return 1 / c[i]
def crc(s, l, o, t, a):
    n = len(np.unique(o)); w = wt(o)
    if 1 / (n + 1) > a: return -np.inf
    u = np.unique(s[t])
    if not len(u): return np.inf
    c = np.array([(l * w)[t & (s <= x)].sum() for x in u]); f = np.nonzero((c + 1) / (n + 1) <= a)[0]
    return u[0] if not len(f) else (np.inf if f[-1] == len(u) - 1 else u[f[-1] + 1])
def fit(S, tr, l, sd):
    w = wt(obj[tr])
    if S == "S1": A = E; mu, d = A[tr].mean(0), A[tr].std(0) + 1e-9; m = Ridge(1.).fit((A[tr] - mu) / d, l[tr], sample_weight=w); return m.predict((A - mu) / d)
    A = dict(S2=z, S3=E, S4=E, S5=EC)[S]; m = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=.05, subsample=.7, random_state=sd) if S == "S4" else RandomForestRegressor(500, min_samples_leaf=5, max_features=1 / 3, random_state=sd, n_jobs=1)
    return m.fit(A[tr], l[tr], sample_weight=w).predict(A)
def run(a):
    S, k, sd, alphas = a; l = loss(k); acc = {x: np.zeros(len(l), bool) for x in alphas}; sc = np.full(len(l), np.nan)
    if S == "S0":
        import run_ablations_a1_to_a6 as ab
        for x in alphas:
            q = ab.CRCPhysRouteCertifier.nested_object_cv(z=z, losses=l, object_ids=obj, alpha=x, topo_ok=topo, com_errors=Dp.com_geom_err_pct_L.to_numpy(float) / 100, stratify_labels=cat, n_outer_folds=5, n_inner_folds=3, cal_fraction=.35, random_state=sd); acc[x] = np.asarray(q.oof_accepted, bool); sc = np.asarray(q.oof_scores, float)
    else:
        r = np.random.default_rng(sd)
        for dev, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(z, cat, groups=obj):
            d = np.unique(obj[dev]); nc = max(1, min(len(d) - 2, int(round(len(d) * .35)))); C = set(r.permutation(d)[:nc]); m = np.isin(obj[dev], list(C)); cal, tr = dev[m], dev[~m]; s = fit(S, tr, l, sd); sc[te] = s[te]
            for x in alphas: acc[x][te] = topo[te] & (s[te] < crc(s[cal], l[cal], obj[cal], topo[cal], x))
    au = roc_auc_score(l >= 1, sc) if 0 < (l >= 1).sum() < len(l) else np.nan
    return [dict(score=S, tol=k, seed=sd, alpha=x, accepted=int(c.sum()), passed=int((l[c] < 1).sum()), share=float((l[c] < 1).mean()) if c.any() else np.nan, acc_loss=float(l[c].mean()) if c.any() else np.nan, risk=float((l * c).mean()), auroc=float(au), by_cat={q: int((cat[c] == q).sum()) for q in np.unique(cat)}) for x, c in acc.items()], (acc.get(.15) if (k, sd) == (1, 42) else None)
if __name__ == "__main__":
    assert np.allclose(loss(1), Dp.inertial_loss); S = ["S0", "S1", "S2", "S3", "S4", "S5"]; J = [(s, 1, k, [.15]) for s in S for k in [42, *range(20)]] + [(s, t, k, [.10, .15, .20, .25, .30]) for s in ("S0", "S3") for t in (.5, 1, 2) for k in range(20)]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: R = list(ex.map(run, J))
    a0 = R[0][1]; print("S0 parity with paper:", int((a0 != Dp.accepted.to_numpy(bool)).sum()), "differences"); n1 = len(S) * 21
    A = pd.DataFrame([r for q, _ in R[:n1] for r in q]); B = pd.DataFrame([r for q, _ in R[n1:] for r in q]); A.to_csv("spec/strong_scores.csv", index=False); B.to_csv("spec/strong_sensitivity.csv", index=False)
    print(A[A.seed == 42].drop(columns=["tol", "seed", "alpha"]).round(3).to_string()); q = ["accepted", "passed", "share", "acc_loss", "risk", "auroc"]
    for f in ("median", "min", "max"): print(f); print(A[A.seed != 42].groupby("score")[q].agg(f).round(3).to_string())
    print(B.groupby(["score", "tol", "alpha"])[q].median().round(3).to_string()); print("pass by tolerance", {k: int((loss(k) < 1).sum()) for k in (.5, 1, 2)})
