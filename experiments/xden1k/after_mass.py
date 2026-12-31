"""secondary analyses of the scored mass predictions (written after the score; nothing is refitted).  python after_mass.py locked_mass/scores.npz"""
import sys,json,numpy as np;Z=np.load(sys.argv[1]);ds=Z["ds"].astype(str);m=Z["ln_mass"];f=Z["fold"];N=["PRISM","untrained","no_vlm","ours"];E={n:np.abs(Z["p_"+n]-m) for n in N};r=np.random.default_rng(1)
def flip(d,D=200000): t=sum(int((np.abs((r.integers(0,2,(4000,len(d)))*2-1)@d)>=abs(d.sum())*(1-1e-9)).sum()) for _ in range(D//4000));return (t+1)/(D+1)
def row(n,q,a="ours",b="PRISM"): d=(E[a]-E[b])[q];c=np.quantile(d[r.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975]);print(f"{n:44s} n {q.sum():4d}  {a} {E[a][q].mean():.3f}  {b} {E[b][q].mean():.3f}  diff {d.mean():+.4f} [{c[0]:+.3f},{c[1]:+.3f}]  better {int((d<0).sum())}  p {flip(d):.5f}")
row("XDen folds 0-2 (choices were made here)",(ds=="xden")&(f<3));row("XDen folds 3-4 (never used for a choice)",(ds=="xden")&(f>=3))
for s in ("allsides","ycb"): row(s,ds==s)
row("both weighed sets, pooled (not planned)",ds!="xden")
for s in ("xden","allsides","ycb"): row(s+": with against without answers",ds==s,"ours","no_vlm");row(s+": no answers against PRISM",ds==s,"no_vlm","PRISM")
for s in ("xden","allsides","ycb"):
    for n in ("PRISM","ours"): e=(Z["p_"+n]-m)[ds==s];print(s,n,"median signed log error %.3f"%np.median(e),"within factor 1.25/1.5/2: "+" ".join("%.1f"%(100*np.mean(np.abs(e)<=np.log(x))) for x in (1.25,1.5,2)),"within 10%%: %.1f"%(100*np.mean(np.abs(np.exp(e)-1)<=.1)))
