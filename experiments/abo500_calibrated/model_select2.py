"""select.py: model selection on the 400 development scenes (PROTOCOL steps 3-4). The test list is used only to drop test ids; no test label is read.
usage: model_select2.py <flags>   flags: any of Q (VLM answers in vlm/), X (catalogue-model predictions in x/) and T (tuned encoder, t/t_<stage>_<seed>.json), or none"""
import json, sys, zipfile, warnings; from pathlib import Path; from multiprocessing import Pool; import numpy as np, pandas as pd
from sklearn.decomposition import PCA; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor; from sklearn.gaussian_process import GaussianProcessRegressor; from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.compose import ColumnTransformer; from scipy.sparse.csgraph import connected_components
warnings.filterwarnings("ignore"); ENC = ["dino", "clip", "siglip"]
def geo(ids):
    D = pd.DataFrame([json.loads((Path("geo") / f"{s}.json").read_text()) for s in ids]); e = np.sort(D[["ex", "ey", "ez"]].values, 1); L = lambda x: np.log(np.maximum(x, 1e-9))
    return np.c_[L(D.vol), L(D.area), L(D.hull_vol), L(D.hull_area), L(e), L(D.ez), D.vol / D.hull_vol, D.vol / e.prod(1), L(D.area ** 1.5 / D.vol), L(D[["i1", "i2", "i3"]].values), np.clip(D.euler, -20, 2)], e
def emb(ids, k): X = np.stack([np.load(Path("emb") / k / f"{s}.npy") for s in ids]); X = X / np.linalg.norm(X, axis=-1, keepdims=True); return X.mean(1)
VK = ["solid_fraction", "material_density_kg_m3", "weight_low_kg", "weight_kg", "weight_high_kg", "sum_of_parts_kg", "similar_product_kg", "final_kg"]
def vlm(ids):   # logs of the numeric answers (clipped to 1e-3..1e4); missing or non-positive -> column median over the rows given to fill(); last column = median of the log weights
    D = np.array([[json.loads((Path("vlm") / f"{s}.json").read_text())["vals"].get(k) for k in VK] for s in ids], float); D[~(D > 0)] = np.nan; L = np.log(np.clip(D, 1e-3, 1e4)); return np.c_[L, np.nanmedian(np.c_[L[:, 2:], np.full(len(L), np.nan)], 1)]
def xm(ids): R = [json.loads((Path("x") / f"{s}.json").read_text())["num"] for s in ids]; D = pd.DataFrame(R).astype(float).values; return np.c_[D, D.mean(1)]
def tm(ids):   # tuned encoder: mean over seeds of [log mass, three law weights]; stage B if present
    F = sorted(Path("t").glob("t_B_*.json")) or sorted(Path("t").glob("t_A_*.json")); J = [json.loads(f.read_text()) for f in F]; return np.mean([[j[s] for s in ids] for j in J], 0)
def fill(A, ref): return np.where(np.isnan(A), np.nanmedian(ref, 0), A)
def groups(ids, e):   # near duplicates: DINOv2 cosine >= .95 and all sorted sizes within 10%
    X = emb(ids, "dino"); X /= np.linalg.norm(X, axis=1, keepdims=True); S = X @ X.T; r = np.abs(np.log(e[:, None] / e[None])).max(-1); return connected_components((S >= .95) & (r <= np.log(1.1)))[1]
def model(name, ng, nq, nxt, sizes):
    nx, nt = nxt; kind, fs = name.split("|"); T = [("g", StandardScaler(), list(range(ng)))] if "G" in fs else []; p = ng
    if "Q" in fs: T.append(("q", StandardScaler(), list(range(p, p + nq))))
    p += nq
    if "X" in fs: T.append(("x", StandardScaler(), list(range(p, p + nx))))
    p += nx
    if "T" in fs: T.append(("t", StandardScaler(), list(range(p, p + nt))))
    p += nt
    if "E" in fs:
        for i, n in enumerate(sizes): T.append((f"e{i}", make_pipeline(PCA(32, random_state=0, whiten=False), StandardScaler(with_std=False)), list(range(p, p + n)))); p += n
    C = ColumnTransformer(T); d = dict(ridge=lambda: RidgeCV(np.logspace(-3, 4, 30)), rf=lambda: RandomForestRegressor(500, min_samples_leaf=2, max_features=.33, random_state=0, n_jobs=1), gb=lambda: GradientBoostingRegressor(loss="huber", n_estimators=400, learning_rate=.03, max_depth=3, subsample=.6, max_features=.33, min_samples_leaf=5, random_state=0),
        gp=lambda: GaussianProcessRegressor(ConstantKernel(4.) * RBF(5., (.3, 1e3)) + WhiteKernel(.3), normalize_y=True, n_restarts_optimizer=1, random_state=0))
    return make_pipeline(C, d[kind]())
def fit_predict(name, X, y, tr, te, ng, nq, nx, sizes):
    if name == "median|": return np.full(len(te), np.median(y[tr]))
    if name == "power|V": return LinearRegression().fit(X[tr, :1], y[tr]).predict(X[te, :1])
    if name == "vlm|only": return X[te, ng + nq - 1]
    if name == "x|only": return X[te, ng + nq + nx[0] - 1]
    if name == "t|only": return X[te, ng + nq + nx[0]]
    return model(name, ng, nq, nx, sizes).fit(X[tr], y[tr]).predict(X[te])
def sets(fl): on = [c for c in "QXT" if c in fl]; u = [""] + ["+" + c for c in on] + (["+Q+X"] if "Q" in on and "X" in on and "T" in on else []) + (["+" + "+".join(on)] if len(on) > 1 else []); return [a + b for b in u for a in ("G", "G+E")]
def names(fl): return ["median|", "power|V"] + [n for c, n in (("Q", "vlm|only"), ("X", "x|only"), ("T", "t|only")) if c in fl] + [f"{k}|{f}" for f in sets(fl) for k in ("ridge", "rf", "gb", "gp")]
def folds(g, seed, k=5):
    u = np.random.default_rng(seed).permutation(np.unique(g)); f = np.empty(len(g), int); n = np.zeros(k, int)
    for c in u: j = int(n.argmin()); f[g == c] = j; n[j] += (g == c).sum()
    return f
def met(lp, y):
    p, t = np.clip(np.exp(lp), .01, 100), np.exp(y); return dict(ade=np.abs(p - t).mean(), alde=np.abs(np.log(p / t)).mean(), ape=(np.abs(p - t) / t).mean(), mnre=np.minimum(p / t, t / p).mean())
def data(ids, fl, dev=None):   # dev = rows used for the fill values (development scenes)
    G, e = geo(ids); E = [emb(ids, k) for k in ENC]; Q = vlm(ids) if "Q" in fl else np.zeros((len(ids), 0)); D = xm(ids) if "X" in fl else np.zeros((len(ids), 0)); U = tm(ids) if "T" in fl else np.zeros((len(ids), 0)); d = np.arange(len(ids)) if dev is None else dev
    if Q.shape[1]: Q = fill(Q, Q[d])
    return np.c_[G, Q, D, U, np.concatenate(E, 1)], e, G.shape[1], Q.shape[1], (D.shape[1], U.shape[1]), [x.shape[1] for x in E]
def ensemble(A, P, fl): return [min((n for n in P if n.endswith("|" + f) and n.split("|")[0] in ("ridge", "rf", "gb", "gp")), key=lambda n: A[n]) for f in sets(fl)]   # best model of each feature set
def job(a):
    r, name = a; f = folds(GR, r); o = np.empty(len(Y))
    for k in range(5): o[f == k] = fit_predict(name, X, Y, np.nonzero(f != k)[0], np.nonzero(f == k)[0], ng, nq, nx, sz)
    return r, name, o
if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else ""; z = zipfile.ZipFile("../abo500/abo_500.zip"); S = json.loads(z.read("abo_500/splits.json")); ids = S["train"] + S["val"]; assert not set(ids) & set(S["test"])
    W = json.loads(z.read("abo_500/filtered_product_weights.json")); Y = np.log([W.get(s, W.get(s.split("_")[0])) for s in ids]); del W
    X, ext, ng, nq, nx, sz = data(ids, q)
    GR = groups(ids, ext); print("scenes", len(ids), "groups", len(np.unique(GR)), flush=True); R = 10; P = {n: np.empty((R, len(Y))) for n in names(q)}
    with Pool(4) as p:
        for r, n, o in p.imap_unordered(job, [(r, n) for r in range(R) for n in names(q)]): P[n][r] = o
    A = {n: np.mean([met(P[n][r], Y)["alde"] for r in range(R)]) for n in P}; m = ensemble(A, P, q); P["mean|" + ";".join(m)] = np.mean([P[n] for n in m], 0)
    T = pd.DataFrame({n: pd.DataFrame([met(P[n][r], Y) for r in range(R)]).mean() for n in P}).T.sort_values("alde"); T["alde_sd"] = [np.std([met(P[n][r], Y)["alde"] for r in range(R)]) for n in T.index]; print(T.round(4).to_string())
    T.to_csv(f"cv_{q or 'base'}.csv"); np.savez(f"cv_pred_{q or 'base'}.npz", y=Y, **{n: P[n] for n in P})
