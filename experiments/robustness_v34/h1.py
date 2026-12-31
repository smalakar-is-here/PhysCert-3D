"""h1.py: the paper's own H1 test (mann_whitney_and_stratified_perm, blocked on method, 2,000 permutations, seed 42) on the accepted sets of strong2.py, split seed 42."""
import numpy as np, strong as S, strong2 as T, run_ablations_a1_to_a6 as ab
from sklearn.model_selection import StratifiedGroupKFold
D, F, l, o, c, t = T.panel("obs"); st = D.paradigm.to_numpy(); A = {"S0": D.accepted.to_numpy(bool)}
for s in ("S2", "S3"):
    acc = np.zeros(len(l), bool); r = np.random.default_rng(42)
    for dev, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(F[s], c, groups=o): cal, tr = T.split(dev, o, r); p = T.fp(s, F[s], tr, l, o, 42); acc[te] = t[te] & (p[te] < S.crc(p[cal], l[cal], o[cal], t[cal], .15))
    A[s] = acc
for s, a in A.items(): q = ab.mann_whitney_and_stratified_perm(l[a], l[~a], strata=(st[a], st[~a]), n_perm=2000, seed=42, alternative="less"); print(s, int(a.sum()), int((l[a] < 1).sum()), "H1 perm p", q["perm_p"], "by method", dict(zip(*np.unique(st[a], return_counts=True))))
