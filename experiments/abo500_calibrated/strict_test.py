import numpy as np, json, sys, model_select2 as M; from pathlib import Path; from scipy.stats import wilcoxon
Y=np.load("cv_pred_X.npz")["y"]; L=lambda d,v:np.stack([np.load(f"{d}/oof_{v}_{r}.npy") for r in range(3)]); e=lambda P:np.abs(np.clip(P,np.log(.01),np.log(100))-Y).mean(0); s=lambda P:{k:round(float(np.mean([M.met(p,Y)[k] for p in P])),4) for k in ("ade","alde","ape","mnre")}
A={"full":L("oof","dimmix"),"full_plain":L("oof","plain")}; [A.__setitem__(n,L(d,v)) for n,d,v in (("s90","oof_s9","dimmix"),("s90_plain","oof_s9","plain"),("s80","oof_s8","dimmix"),("random80","oof_r8","dimmix")) if Path(d).exists()]
for n,P in A.items(): print(n,s(P))
g=np.random.default_rng(42); I=g.integers(0,400,(10000,400))
for a,b in (("full","full_plain"),("s90","s90_plain"),("full","s90"),("random80","s80"),("full","random80")):
    if a in A and b in A: d=e(A[a])-e(A[b]); print(f"{a} minus {b}: ALDE {d.mean():.4f} 95% CI {np.percentile(d[I].mean(1),[2.5,97.5]).round(4).tolist()} one-sided Wilcoxon p {wilcoxon(d,alternative='less').pvalue:.4f}")
