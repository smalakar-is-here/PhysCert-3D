"""final_all.py lock|score: AMENDMENT_6. 'lock' writes and hashes all test predictions (no test weight is read). 'score' refuses to run twice and is the only code that opens the test weights."""
import sys, json, hashlib, zipfile; import numpy as np, pandas as pd, model_select2 as M; from pathlib import Path
S90 = "../s90/sota"; F, H, O = Path("test_locked.csv"), Path("test_locked.sha256"), Path("test_score.json"); z = zipfile.ZipFile("../abo500/abo_500.zip"); S = json.loads(z.read("abo_500/splits.json")); dev, te = S["train"] + S["val"], S["test"]; sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(ids): w = json.loads(z.read("abo_500/filtered_product_weights.json")); return np.array([w.get(s, w.get(s.split("_")[0])) for s in ids], float)
if sys.argv[1] == "lock":
    assert not F.exists() and not O.exists(); sel = json.load(open("compare.json"))["selected"]; y = np.log(weights(dev)); Y = np.r_[y, np.zeros(100)]; tr, ti = np.arange(400), np.arange(400, 500); C = {}
    def cv(n):
        fl = "".join(c for c in "QXT" if any(c in p.split("|")[1].split("+") for p in (n.split("|", 1)[1].split(";") if n.startswith("mean|") else [n])) or (n == "t|only" and c == "T"))
        if fl not in C: C[fl] = M.data(dev + te, fl, tr)
        X, e, ng, nq, nx, sz = C[fl]; L = n.split("|", 1)[1].split(";") if n.startswith("mean|") else [n]; return np.mean([M.fit_predict(k, X, Y, tr, ti, ng, nq, nx, sz) for k in L], 0)
    net = lambda v, d=".": np.load(f"{d}/test_part_{v}.npy"); P = dict(dimmix=net("dimmix"), plain=net("plain"), dimmix_s90=net("dimmix", S90), tuned_only=cv("t|only"), gb_GE=cv("gb|G+E"), gb_GEX=cv("gb|G+E+X"))
    P = {"primary": P["dimmix"] if sel == "net:dimmix" else net("plain") if sel == "net:plain" else (P["dimmix"] + cv(sel.split("+", 1)[1])) / 2 if sel.startswith("mean2:dimmix+") else cv(sel)} | P
    assert all(v.shape == (100,) and np.isfinite(v).all() for v in P.values()); g = M.groups(dev + te, M.geo(dev + te)[1]); D = pd.DataFrame({"scene": te, "near_dup_of_dev": np.isin(g[400:], g[:400])} | {k: np.exp(v) for k, v in P.items()}); D.to_csv(F, index=False); H.write_text(f"{sha(F)}  {F}\n"); json.dump(dict(selected=sel, tuned_encoders=[p.name for p in sorted(Path('t').glob('t_B_*.json'))]), open("test_locked_model.json", "w"), indent=1); print("LOCKED", sel, H.read_text(), int(D.near_dup_of_dev.sum()), "near duplicates")
else:
    assert not O.exists() and sha(F) == H.read_text().split()[0]; D = pd.read_csv(F); assert D.scene.tolist() == te; t = weights(te); K = ("ade", "alde", "ape", "mnre"); B = dict(ade=4.73, alde=.457, ape=.512, mnre=.667)
    def f(p, i): p, q = np.clip(p[i], .01, 100), t[i]; return np.array([np.abs(p - q).mean(), np.abs(np.log(p / q)).mean(), (np.abs(p - q) / q).mean(), np.minimum(p / q, q / p).mean()])
    def rep(p, i): r = np.random.default_rng(42); b = np.percentile([f(p, r.choice(i, len(i))) for _ in range(10000)], [2.5, 97.5], axis=0); v = f(p, i); return {k: [round(float(x), 4) for x in (v[j], b[0, j], b[1, j])] for j, k in enumerate(K)} | {"n": len(i)}
    a, n = np.arange(100), np.nonzero(~D.near_dup_of_dev.values)[0]; R = {m: dict(all=rep(D[m].values, a), without_near_duplicates=rep(D[m].values, n)) for m in D.columns[2:]}; w = lambda k, x: ("clearly better" if (x[2] < B[k] if k != "mnre" else x[1] > B[k]) else "better" if (x[0] < B[k] if k != "mnre" else x[0] > B[k]) else "not better")
    R = dict(best_published=B, claim={k: w(k, R["primary"]["all"][k]) for k in K}, results=R); O.write_text(json.dumps(R, indent=1)); D.assign(true_kg=t).to_csv("test_scored.csv", index=False); print(json.dumps(R["claim"])); [print(m, s, {k: v[s][k] for k in K}) for m, v in R["results"].items() for s in v]
