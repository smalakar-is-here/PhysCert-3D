"""uiu, development only: zero-shot value of the balance answers (X6).  python baleval.py <bal dir> [tree:e1 ...]"""
import sys;A=sys.argv[1:];sys.argv=["fe.py"];from fe import *
k=(pt/dg*100);y=X[:,1];lo=np.minimum.reduceat(y,o[:-1])-.5;hi=np.maximum.reduceat(y,o[:-1])+.5;H=hi-lo;cv=sg(y)/n;d=(z["com"][:,1]-cv)*k
have=np.array([os.path.exists(f"{A[0]}/{i}.npz") for i in ids]);Q=[np.load(f"{A[0]}/{i}.npz") if h else None for i,h in zip(ids,have)];g=lambda f:np.array([f(q) if q is not None else np.nan for q in Q],float)
S={"log-odds":g(lambda q:q["lo"].mean()),"order 1":g(lambda q:q["lo"][0]),"order 2":g(lambda q:q["lo"][1]),"height answer":g(lambda q:q["a"][2]-q["cv"]),"log density ratio":g(lambda q:np.log(max(q["a"][0],.02)/max(q["a"][1],.02)))}
for s in A[1:]: S[s]=(sg(nz(read(s))*y)-cv)*k
for m,v in S.items(): t=have&np.isfinite(v);print(f"{m:20s} n {t.sum()} corr {np.corrcoef(v[t],d[t])[0,1]:.3f} rank {np.corrcoef(np.argsort(np.argsort(v[t])),np.argsort(np.argsort(d[t])))[0,1]:.3f} weighted sign accuracy {(abs(d[t])*(np.sign(v[t])==np.sign(d[t]))).sum()/abs(d[t]).sum():.3f} (zero {np.mean(v[t]==0):.2f})")
t=have&np.isfinite(S["height answer"]);v=S["height answer"]/100*H*k
for w in (.1,.25,.5,1): print("height answer x",w,"vertical error",np.abs(d[t]-w*v[t]).mean().round(3),"uniform",np.abs(d[t]).mean().round(3))
