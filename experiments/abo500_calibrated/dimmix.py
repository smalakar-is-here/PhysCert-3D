"""dimmix.py <variant> <repeat> [final]: AMENDMENT_3. variants: dimmix plain solid nosize norender nophoto. Writes oof_<variant>_<repeat>.npy (log mass, 400 dev scenes)
or test_part_<variant>.npy with 'final'. Reads development labels and catalogue weights only."""
import json, sys, zipfile, time; from pathlib import Path; import numpy as np, pandas as pd, torch; import model_select2 as M; N = torch.nn; dev_ = "cuda" if torch.cuda.is_available() else "cpu"
if dev_ == "cpu": torch.set_num_threads(4)
var, rep = sys.argv[1], int(sys.argv[2]); final = "final" in sys.argv; K = ["siglip", "clip", "dino"]; nrm = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
z = zipfile.ZipFile("../abo500/abo_500.zip"); S = json.loads(z.read("abo_500/splits.json")); ids = S["train"] + S["val"]; W = json.loads(z.read("abo_500/filtered_product_weights.json")); Y = np.log([W.get(s, W.get(s.split("_")[0])) for s in ids]).astype(np.float32); del W; te = S["test"]
def emb(root, L): return np.concatenate([nrm(np.stack([np.load(Path(root) / k / f"{s}.npy") for s in L])) for k in K], -1).astype(np.float32)   # n, 6, d
def geo(root, L):   # measures (log V, A, E) and scale-free shape of the hull
    D = pd.DataFrame([json.loads((Path(root) / f"{s}.json").read_text()) for s in L]); e = np.sort(D[["ex", "ey", "ez"]].values, 1); V, A = np.maximum(D.vol.values, 1e-9), np.maximum(D.area.values, 1e-9); E = e.sum(1); l = lambda x: np.log(np.maximum(x, 1e-6))
    return np.c_[l(V), l(A), l(E)], np.c_[l(V / E**3 * 27), l(A / E**2 * 4.5), l(e[:, 0] / e[:, 2]), l(e[:, 1] / e[:, 2]), l(D.ez / E), V / D.hull_vol, V / e.prod(1), l(D[["i1", "i2", "i3"]].values), np.clip(D.euler, -20, 2) / 10, np.ones(len(D))]
def photo():
    P = {p: i for i, p in enumerate(Path("photo/paths.txt").read_text().split("\n"))}; C = pd.read_pickle("catalog500_clean.pkl"); i = C.path.map(P).values.astype(int); X = np.concatenate([nrm(np.load(f"photo/{k}.npy")[i].astype(np.float32)) for k in K], -1)[:, None]; e = np.maximum(np.sort(C[["s1", "s2", "s3"]].values.astype(float), 1), 1e-3); E = e.sum(1); V, A = e.prod(1) * .5, 1.5 * (e[:, 0] * e[:, 1] + e[:, 0] * e[:, 2] + e[:, 1] * e[:, 2]); l = np.log
    G = np.zeros((len(C), 12)); G[:, 0], G[:, 1], G[:, 2], G[:, 3] = l(V / E**3 * 27), l(A / E**2 * 4.5), l(e[:, 0] / e[:, 2]), l(e[:, 1] / e[:, 2]); return X, np.c_[l(V), l(A), l(E)], G, l(C.kg.values)
class Net(N.Module):
    def __init__(s, d, g, v):
        super().__init__(); s.v = v; s.enc = N.Sequential(N.LayerNorm(d), N.Linear(d, 512), N.GELU(), N.Dropout(.2), N.Linear(512, 256)); s.sh = N.Sequential(N.Linear(g, 64), N.GELU(), N.Linear(64, 64)); s.sz = N.Sequential(N.Linear(3, 32), N.GELU(), N.Linear(32, 32)); s.tr = N.Sequential(N.LayerNorm(352), N.Dropout(.3), N.Linear(352, 256), N.GELU(), N.Dropout(.2)); s.pi, s.co, s.di = N.Linear(256, 3), N.Linear(256, 3), N.Linear(256, 1)
        lo, hi = torch.log(torch.tensor([5., .02, .005])), torch.log(torch.tensor([9000., 300., 100.])); s.register_buffer("lo", lo); s.register_buffer("hi", hi); N.init.zeros_(s.pi.weight); N.init.zeros_(s.co.weight); N.init.zeros_(s.di.weight)
    def forward(s, x, m, g, msk=None):   # x: b, views, d
        h = s.enc(x); h = h.mean(1) if msk is None else (h * msk[..., None]).sum(1) / msk.sum(1, keepdim=True); q = s.sz((m - m.new_tensor([-4., .5, .5])) / 2); q = q * 0 if s.v == "nosize" else q; t = s.tr(torch.cat([h, s.sh(g), q], 1))
        if s.v == "plain": return s.di(t)[:, 0] + .8 * m[:, 0] + 3.5, None
        c = s.lo + (s.hi - s.lo) * torch.sigmoid(s.co(t)); p = s.pi(t)
        if s.v == "solid": return c[:, 0] + m[:, 0], None
        lp = torch.log_softmax(p, 1); return torch.logsumexp(lp + c + m, 1), lp
def fit(net, X, m, g, y, ep, lr, bs=256, seed=0, w=None):
    o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.05); n = len(y); steps = ep * (n // bs + 1); sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=steps, pct_start=.15); G = torch.Generator().manual_seed(seed); w = torch.ones(n) if w is None else w
    net.train()
    for _ in range(ep):
        for b in torch.randperm(n, generator=G).split(bs):
            x = X[b].to(dev_); k = None if x.shape[1] == 1 else (torch.rand(len(b), x.shape[1], device=dev_) < .6).float(); k = None if k is None else torch.where(k.sum(1, keepdim=True) == 0, torch.ones_like(k), k); jit = torch.randn(len(b), 1, device=dev_) * .02 * torch.tensor([[3., 2., 1.]], device=dev_)
            p, _ = net(x, m[b].to(dev_) + jit, g[b].to(dev_), k); l = ((p - y[b].to(dev_)).abs() * w[b].to(dev_)).mean(); o.zero_grad(); l.backward(); N.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sc.step()
    net.eval(); return net
T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32); t0 = time.time(); X, (m, g) = emb("emb", ids), geo("geo", ids); arch = {"norender": "dimmix", "nophoto": "dimmix"}.get(var, var)
if var != "nophoto": Px, Pm, Pg, Py = photo()
if var != "norender":
    rid = [p.stem for p in sorted(Path("rgeo").glob("*.json")) if (Path("remb/dino") / p.name.replace(".json", ".npy")).exists()]; kg = pd.read_pickle("catalog500_clean.pkl").drop_duplicates("mid").set_index("mid").kg; rid = [s for s in rid if s in kg.index]; Rx, (Rm, Rg), Ry = emb("remb", rid), geo("rgeo", rid), np.log(kg.loc[rid].values)
print("photos", len(Py) if var != "nophoto" else 0, "renders", len(rid) if var != "norender" else 0, dev_, round(time.time() - t0), "s", flush=True)
mu, sd = g.mean(0), g.std(0) + 1e-6; mu[-1], sd[-1] = 0, 1; zs = lambda a: np.clip((a - mu) / sd, -5, 5); SEEDS = 5; base = {}
for sd_ in range(SEEDS):   # stage 1 uses no benchmark scene, so it is shared by all folds
    torch.manual_seed(100 * rep + sd_); net = Net(X.shape[-1], g.shape[1], arch).to(dev_)
    if var != "nophoto": fit(net, T(Px), T(Pm), T(np.c_[zs(Pg)[:, :4], np.zeros((len(Pg), 8))]), T(Py), 12, 1.5e-3, seed=sd_)
    base[sd_] = {k: v.clone() for k, v in net.state_dict().items()}
print("stage 1", round(time.time() - t0), "s", flush=True)
def run(tr, Xe, me, ge):
    P = []; L = []
    for sd_ in range(SEEDS):
        torch.manual_seed(100 * rep + sd_); net = Net(X.shape[-1], g.shape[1], arch).to(dev_); net.load_state_dict(base[sd_])
        A = (X[tr], m[tr], g[tr], Y[tr]) if var == "norender" else tuple(np.concatenate([a, b[tr]]) for a, b in ((Rx, X), (Rm, m), (Rg, g), (Ry, Y))); w = torch.ones(len(A[3])); w[-len(tr):] = 2.   # benchmark-domain rows count double
        fit(net, T(A[0]), T(A[1]), T(zs(A[2])), T(A[3]), 30 if var == "norender" else 14, 8e-4, bs=64 if var == "norender" else 256, seed=sd_, w=w)
        with torch.inference_mode(): p, lp = net(T(Xe).to(dev_), T(me).to(dev_), T(zs(ge)).to(dev_)); P.append(p.cpu().numpy()); L.append(np.zeros((len(p), 3)) if lp is None else lp.exp().cpu().numpy())
    return np.mean(P, 0), np.mean(L, 0)
if final: p, l = run(np.arange(400), emb("emb", te), *geo("geo", te)); np.save(f"test_part_{var}.npy", p); np.save(f"test_law_{var}.npy", l)
else:
    f = M.folds(M.groups(ids, np.sort([[json.loads((Path("geo") / f"{s}.json").read_text())[k] for k in ("ex", "ey", "ez")] for s in ids], 1)), rep); o = np.empty(400); l = np.empty((400, 3))
    for k in range(5): e = np.nonzero(f == k)[0]; o[e], l[e] = run(np.nonzero(f != k)[0], X[e], m[e], g[e])
    np.save(f"oof_{var}_{rep}.npy", o); np.save(f"law_{var}_{rep}.npy", l); print(var, rep, {k: round(float(v), 4) for k, v in M.met(o, Y).items()}, "laws", l.mean(0).round(2), round(time.time() - t0), "s", flush=True)
