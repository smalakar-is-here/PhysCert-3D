"""Recompute the main numbers of the paper from the tables in results/. Needs numpy and pandas only; run from the repository root."""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1] / "results"; S = R / "final_specific_inertia/spec/final"; bad = 0

def check(name, value, paper, tol):
    global bad
    ok = abs(value - paper) <= tol; bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name:<58} {value:10.4g}  paper {paper:g}")

def auroc(score, fail):   # rank form, average ranks for ties; open meshes always rank last
    r = pd.Series(score).rank().values; f = np.asarray(fail, bool); n, m = f.sum(), (~f).sum()
    return (r[f].sum() - n * (n + 1) / 2) / (n * m)

for key, label, n_ok, n_acc, n_good, loss, au in (("obs", "images only", 99, 48, 18, .812, .751), ("truebox", "CAD box and features", 109, 123, 86, .407, .942)):
    d = pd.read_csv(S / key / "oof_accepted.csv"); a = d[d.accepted.astype(bool)]; good = lambda x: int((x.inertial_loss < 1).sum())
    check(f"{label}: meshes", len(d), 539, 0); check(f"{label}: within both tolerances", good(d), n_ok, 0)
    check(f"{label}: accepted", len(a), n_acc, 0); check(f"{label}: accepted and within tolerance", good(a), n_good, 0)
    check(f"{label}: mean loss of accepted meshes", a.inertial_loss.mean(), loss, .0006); check(f"{label}: AUROC", auroc(np.where(d.topo_ok, d.score, np.inf), d.composite_fail), au, .0006)
    if key == "obs":
        v = d[d.paradigm.str.startswith("VH")]; check("visual hull: median volume ratio", v.volume_ratio.median(), 2.40, .006)

F = R / "abo500_sota/final_test"; locked = F / "test_locked.csv"
same = hashlib.sha256(locked.read_bytes()).hexdigest() == (F / "test_locked.sha256").read_text().split()[0]; bad += not same
print("ok   ABO-500 predictions match the hash written before scoring" if same else "DIFF ABO-500 prediction hash")
p, t = pd.read_csv(locked), pd.read_csv(F / "test_scored.csv"); assert (p.scene == t.scene).all(); y = t.true_kg.values
for col, vals in (("dimmix", (2.62, .270, .334, .797)), ("plain", (2.71, .294, .352, .777))):
    x = np.clip(p[col].values, .01, 100); e = np.abs(x - y)
    for m, v, w in zip(("ADE (kg)", "ALDE", "APE", "MnRE"), (e.mean(), np.abs(np.log(x / y)).mean(), (e / y).mean(), np.minimum(x / y, y / x).mean()), vals): check(f"ABO-500 {col}: {m}", v, w, .006 if m[:3] == "ADE" else .0006)
print("all numbers agree" if not bad else f"{bad} differences"); sys.exit(bool(bad))
