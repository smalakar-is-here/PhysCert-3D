"""select.py: model selection on the 400 development scenes (PROTOCOL steps 3-4). The test list is used only to drop test ids; no test label is read.
usage: select.py [--q]   (--q adds the VLM answers in vlm/<scene>.json)"""
import json, sys, zipfile, warnings; from pathlib import Path; from multiprocessing import Pool; import numpy as np, pandas as pd
from sklearn.decomposition import PCA; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor; from sklearn.gaussian_process import GaussianProcessRegressor; from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.compose import ColumnTransformer; from scipy.sparse.csgraph import connected_components
warnings.filterwarnings("ignore"); ENC = ["dino", "clip", "siglip"]
def geo(ids):
    D = pd.DataFrame([json.loads((Path("geo") / f"{s}.json").read_text()) for s in ids]); e = np.sort(D[["ex", "ey", "ez"]].values, 1); L = lambda x: np.log(np.maximum(x, 1e-9))
    return np.c_[L(D.vol), L(D.area), L(D.hull_vol), L(D.hull_area), L(e), L(D.ez), D.vol / D.hull_vol, D.vol / e.prod(1), L(D.area ** 1.5 / D.vol), L(D[["i1", "i2", "i3"]].values), np.clip(D.euler, -20, 2)], e
def emb(ids, k): X = np.stack([np.load(Path("emb") / k / f"{s}.npy") for s in ids]); X = X / np.linalg.norm(X, axis=-1, keepdims=True); return X.mean(1)
def vlm(ids):   # log of every numeric answer, plus material and structure answers as given by vlm.py; missing -> column median
    R = [json.loads((Path("vlm") / f"{s}.json").read_text())["num"] for s in ids]; D = pd.DataFrame(R).astype(float); return D
def groups(ids, e):   # near duplicates: DINOv2 cosine >= .95 and all sorted sizes within 10%
    X = emb(ids, "dino"); X /= np.linalg.norm(X, axis=1, keepdims=True); S = X @ X.T; r = np.abs(np.log(e[:, None] / e[None])).max(-1); return connected_components((S >= .95) & (r <= np.log(1.1)))[1]
def model(name, ng, nq, sizes):
    kind, fs = name.split("|"); T = [("g", StandardScaler(), list(range(ng)))] if "G" in fs else []; p = ng
    if "Q" in fs: T.append(("q", StandardScaler(), list(range(p, p + nq))))
    p += nq
    if "E" in fs:
        for i, n in enumerate(sizes): T.append((f"e{i}", make_pipeline(PCA(32, random_state=0, whiten=False), StandardScaler(with_std=False)), list(range(p, p + n)))); p += n
    C = ColumnTransformer(T); d = dict(ridge=lambda: RidgeCV(np.logspace(-3, 4, 30)), rf=lambda: RandomForestRegressor(500, min_samples_leaf=2, max_features=.33, random_state=0, n_jobs=1), gb=lambda: GradientBoostingRegressor(loss="huber", n_estimators=400, learning_rate=.03, max_depth=3, subsample=.6, max_features=.33, min_samples_leaf=5, random_state=0),
        gp=lambda: GaussianProcessRegressor(ConstantKernel(4.) * RBF(5., (.3, 1e3)) + WhiteKernel(.3), normalize_y=True, n_restarts_optimizer=1, random_state=0))
    return make_pipeline(C, d[kind]())
def fit_predict(name, X, y, tr, te, ng, nq, sizes):
    if name == "median|": return np.full(len(te), np.median(y[tr]))
    if name == "power|V": return LinearRegression().fit(X[tr, :1], y[tr]).predict(X[te, :1])
    return model(name, ng, nq, sizes).fit(X[tr], y[tr]).predict(X[te])
def names(q): return ["median|", "power|V"] + [f"{k}|{f}" for f in (["G", "G+E"] + (["G+Q", "G+E+Q"] if q else [])) for k in ("ridge", "rf", "gb", "gp")]
def folds(g, seed, k=5):
    u = np.random.default_rng(seed).permutation(np.unique(g)); f = np.empty(len(g), int); n = np.zeros(k, int)
    for c in u: j = int(n.argmin()); f[g == c] = j; n[j] += (g == c).sum()
    return f
def met(lp, y):
    p, t = np.clip(np.exp(lp), .01, 100), np.exp(y); return dict(ade=np.abs(p - t).mean(), alde=np.abs(np.log(p / t)).mean(), ape=(np.abs(p - t) / t).mean(), mnre=np.minimum(p / t, t / p).mean())
def data(ids, q):
    G, e = geo(ids); E = [emb(ids, k) for k in ENC]; Q = vlm(ids).values if q else np.zeros((len(ids), 0)); return np.c_[G, Q, np.concatenate(E, 1)], e, G.shape[1], Q.shape[1], [x.shape[1] for x in E]
def ensemble(A, P, q):   # plain mean of the log predictions of the best model of each feature set
    sets = ["G", "G+E"] + (["G+Q", "G+E+Q"] if q else []); return [min((n for n in P if n.endswith("|" + f)), key=lambda n: A[n]) for f in sets]
def job(a):
    r, name = a; f = folds(GR, r); o = np.empty(len(Y))
    for k in range(5): o[f == k] = fit_predict(name, X, Y, np.nonzero(f != k)[0], np.nonzero(f == k)[0], ng, nq, sz)
    return r, name, o
if __name__ == "__main__":
    q = "--q" in sys.argv; z = zipfile.ZipFile("../abo500/abo_500.zip"); S = json.loads(z.read("abo_500/splits.json")); ids = S["train"] + S["val"]; assert not set(ids) & set(S["test"])
    W = json.loads(z.read("abo_500/filtered_product_weights.json")); Y = np.log([W.get(s, W.get(s.split("_")[0])) for s in ids]); del W
    X, ext, ng, nq, sz = data(ids, q)
    if nq: Qc = X[:, ng:ng + nq]; med = np.nanmedian(Qc, 0); Qc[np.isnan(Qc)] = np.take(med, np.nonzero(np.isnan(Qc))[1])
    GR = groups(ids, ext); print("scenes", len(ids), "groups", len(np.unique(GR)), flush=True); R = 10; P = {n: np.empty((R, len(Y))) for n in names(q)}
    with Pool(4) as p:
        for r, n, o in p.imap_unordered(job, [(r, n) for r in range(R) for n in names(q)]): P[n][r] = o
    A = {n: np.mean([met(P[n][r], Y)["alde"] for r in range(R)]) for n in P}; m = ensemble(A, P, q); P["mean|" + ";".join(m)] = np.mean([P[n] for n in m], 0)
    T = pd.DataFrame({n: pd.DataFrame([met(P[n][r], Y) for r in range(R)]).mean() for n in P}).T.sort_values("alde"); T["alde_sd"] = [np.std([met(P[n][r], Y)["alde"] for r in range(R)]) for n in T.index]; print(T.round(4).to_string())
    T.to_csv(f"cv{'_q' if q else ''}.csv"); np.savez(f"cv_pred{'_q' if q else ''}.npz", y=Y, **{n: P[n] for n in P})
