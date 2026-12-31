"""xmodel.py: mass models trained on the public ABO catalogue without the 500 benchmark products and their variants (stricter than AMENDMENT_1 B).
Input: photo embeddings + sorted log sizes. Output x/<scene>.json for all 500 scenes: log-mass predictions, used as features. No benchmark label is read."""
import json, zipfile; from pathlib import Path; import numpy as np, pandas as pd, torch; from sklearn.decomposition import PCA; from sklearn.ensemble import HistGradientBoostingRegressor
torch.set_num_threads(6); K = ["siglip", "clip", "dino"]; PH = Path("photo"); S = json.loads(zipfile.ZipFile("../abo500/abo_500.zip").read("abo_500/splits.json")); ids = S["train"] + S["val"] + S["test"]
P = {p: i for i, p in enumerate((PH / "paths.txt").read_text().split("\n"))}; E = {k: np.load(PH / f"{k}.npy").astype(np.float32) for k in K}; C = pd.read_pickle("catalog500.pkl"); R = pd.read_pickle("catalog500_ref.pkl"); C["i"] = C.path.map(P); C = C[C.i.notna() & ~np.isnan(E["dino"][C.i.fillna(0).astype(int), 0])]; C["i"] = C.i.astype(int)
nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); V = {k: nrm(nrm(np.stack([np.load(Path("emb") / k / f"{s}.npy") for s in ids])).mean(1)).astype(np.float32) for k in K}
G = [json.loads((Path("geo") / f"{s}.json").read_text()) for s in ids]; Z = np.log(np.sort([[g["ex"], g["ey"], g["ez"]] for g in G], 1)); c = np.log(np.maximum(C[["s1", "s2", "s3"]].values.astype(float), 1e-4))
# image check for products whose size matches a benchmark product within 2%
rs = R.dropna(subset=["s1"]); rl = np.log(np.maximum(rs[["s1", "s2", "s3"]].values.astype(float), 1e-4)); rp = [P.get(p) for p in rs.path]; D = nrm(E["dino"]); drop = []
for j, i in enumerate(C.i):
    n = np.nonzero(np.abs(rl - c[j]).max(1) <= np.log(1.02))[0]; drop.append(any(rp[a] is not None and D[rp[a]] @ D[i] >= .9 for a in n) or (len(n) > 0 and float((V["dino"] @ D[i]).max()) >= .9))
drop = np.array(drop); C, c = C[~drop], c[~drop]; print("size+image variants removed", int(drop.sum()), "training rows", len(C), "with 3D model", int(C.ex.notna().sum()), flush=True)
y = np.log(C.kg.values).astype(np.float32); f3 = C.ex.notna().values; box = lambda s: np.c_[s, s.sum(1), s[:, 2] - s[:, 0], s[:, 1] - s[:, 0]]; X = np.concatenate([nrm(E[k][C.i]) for k in K], 1); Xs = np.concatenate([V[k] for k in K], 1); sz, szs = box(c).astype(np.float32), box(Z).astype(np.float32); m, s = sz.mean(0), sz.std(0); sz, szs = (sz - m) / s, (szs - m) / s
rng = np.random.default_rng(0); val = rng.random(len(y)) < .1; out = {}; al = lambda p, t: float(np.abs(p - t).mean())
def mlp(tr, seed, ep=14, noise=.05):
    torch.manual_seed(seed); N = torch.nn; d = [E[k].shape[1] for k in K]; net = N.Sequential(N.Linear(X.shape[1] + sz.shape[1], 512), N.GELU(), N.Dropout(.3), N.Linear(512, 256), N.GELU(), N.Dropout(.2), N.Linear(256, 1)); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ep * (len(tr) // 256 + 1)); sc = float(np.sqrt(X.shape[1] / 3))
    A, B, Y = torch.tensor(X[tr] * sc), torch.tensor(sz[tr]), torch.tensor(y[tr]); mu = Y.mean(); g = torch.Generator().manual_seed(seed)
    for e in range(ep):
        net.train()
        for b in torch.randperm(len(tr), generator=g).split(256): opt.zero_grad(); l = (net(torch.cat([A[b], B[b] + noise * torch.randn_like(B[b])], 1))[:, 0] + mu - Y[b]).abs().mean(); l.backward(); opt.step(); sch.step()
    net.eval(); return lambda a, b: (net(torch.tensor(np.c_[a * sc, b], dtype=torch.float32))[:, 0] + mu).detach().numpy()
pc = PCA(96, random_state=0).fit(X); A, As = np.c_[pc.transform(X), sz], np.c_[pc.transform(Xs), szs]
for n, sel in (("all", np.ones(len(y), bool)), ("m3d", f3)):
    tr, va = np.nonzero(sel & ~val)[0], np.nonzero(sel & val & f3)[0]; h = HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1., random_state=0).fit(A[tr], y[tr]); out[f"gb_{n}"] = h.predict(As)
    F = [mlp(tr, i, ep=14 if n == "all" else 24) for i in range(4)]; out[f"mlp_{n}"] = np.mean([f(Xs, szs) for f in F], 0); print(n, "rows", len(tr), "| held-out catalogue ALDE (3D products): gb", round(al(h.predict(A[va]), y[va]), 3), "mlp", round(al(np.mean([f(X[va], sz[va]) for f in F], 0), y[va]), 3), "median", round(al(np.median(y[tr]), y[va]), 3), flush=True)
Path("x").mkdir(exist_ok=True); [(Path("x") / f"{i}.json").write_text(json.dumps({"num": {k: float(v[j]) for k, v in out.items()}})) for j, i in enumerate(ids)]; print("X_DONE", len(ids))
