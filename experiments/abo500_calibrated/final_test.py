"""final_test.py <flags> <model name from the cv table>: PROTOCOL step 5. 'predict' refits on all 400 development scenes, writes and hashes 100 test predictions.
'score' runs once (refuses if a score file exists) and is the only code that reads test weights."""
import hashlib, json, os, sys, zipfile; import numpy as np, pandas as pd; import model_select2 as M
from pathlib import Path; mode, fl, name = sys.argv[1:4]; F = Path("test_predictions.csv"); z = zipfile.ZipFile("../abo500/abo_500.zip"); S = json.loads(z.read("abo_500/splits.json")); dev = S["train"] + S["val"]; te = S["test"]; W = lambda ids: np.array([(lambda w: w.get(s, w.get(s.split("_")[0])))(json.loads(z.read("abo_500/filtered_product_weights.json"))) for s in ids], float) if ids else None
if mode == "predict":
    assert not F.exists(); y = np.log(W(dev)); X, e, ng, nq, nx, sz = M.data(dev + te, fl, np.arange(400)); tr, ti = np.arange(400), np.arange(400, 500); Y = np.r_[y, np.zeros(100)]
    net = lambda v: np.load(f"test_part_{v}.npy"); P = {}   # network parts come from: dimmix.py <variant> 0 final (refit on all 400)
    if name.startswith("net:"): P[name] = net(name[4:]); lp = P[name]
    else:
        two = name.startswith("mean2:dimmix+"); cv = name[len("mean2:dimmix+"):] if two else name; parts = cv.split("|", 1)[1].split(";") if cv.startswith("mean|") else [cv]; P = {n: M.fit_predict(n, X, Y, tr, ti, ng, nq, nx, sz) for n in parts}; lp = np.mean(list(P.values()), 0)
        if two: P["net:dimmix"] = net("dimmix"); lp = (lp + P["net:dimmix"]) / 2
    g = M.groups(dev + te, e); near = np.isin(g[400:], g[:400]); pd.DataFrame(dict(scene=te, pred_kg=np.exp(lp), near_dup_of_dev=near, **{f"part_{n}": np.exp(v) for n, v in P.items()})).to_csv(F, index=False)
    Path("test_predictions.sha256").write_text(hashlib.sha256(F.read_bytes()).hexdigest() + "  test_predictions.csv\n"); json.dump(dict(flags=fl, model=name, near_duplicates=int(near.sum())), open("test_model.json", "w"), indent=1); print(Path("test_predictions.sha256").read_text(), near.sum(), "near duplicates")
else:
    O = Path("test_score.json"); assert not O.exists() and hashlib.sha256(F.read_bytes()).hexdigest() in Path("test_predictions.sha256").read_text(); D = pd.read_csv(F); t = W(te); p = np.clip(D.pred_kg.values, .01, 100); f = lambda i: np.array([np.abs(p[i] - t[i]).mean(), np.abs(np.log(p[i] / t[i])).mean(), (np.abs(p[i] - t[i]) / t[i]).mean(), np.minimum(p[i] / t[i], t[i] / p[i]).mean()])
    def rep(i): r = np.random.default_rng(42); B = np.array([f(r.choice(i, len(i))) for _ in range(10000)]); v = f(i); return {k: [round(float(v[j]), 4), *np.percentile(B[:, j], [2.5, 97.5]).round(4).tolist()] for j, k in enumerate(("ade_kg", "alde", "ape", "mnre"))} | {"n": len(i)}
    best = dict(ade_kg=4.73, alde=.457, ape=.512, mnre=.667); r = dict(all=rep(np.arange(100)), without_near_duplicates=rep(np.nonzero(~D.near_dup_of_dev.values)[0]), best_published=best); a = r["all"]
    r["claim"] = {k: ("clearly better" if (a[k][2] < b if k != "mnre" else a[k][1] > b) else "better" if (a[k][0] < b if k != "mnre" else a[k][0] > b) else "not better") for k, b in best.items()}; O.write_text(json.dumps(r, indent=1)); print(O.read_text())
