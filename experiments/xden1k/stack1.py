"""uiu, development only: cross-fitted combination of object-level offsets (least absolute error, few parameters)."""
import sys;A=sys.argv[1:];sys.argv=["fe.py"];from fe import *;from scipy.optimize import minimize
k=(pt/dg*100)[:,None];cv=sg(X)/n[:,None];d=(z["com"]-cv)*k
def get(s):
    if "~" in s: f,key=s.split("~");return np.load(f)[key]
    return (sg(nz(read(s))[:,None]*X)-cv)*k
S={s:get(s) for s in A};err=lambda g:np.linalg.norm(d-g,axis=1).mean()
for s,g in S.items(): print(f"{s:28s} {err(g):.3f} corr_y {np.corrcoef(g[:,1],d[:,1])[0,1]:.3f}")
np.savez("stack_src.npz",d=d,**{s.replace(":","_").replace("~","_").replace("|","_"):g for s,g in S.items()})
def lad(P,tr,l2=.02): f=lambda w:np.linalg.norm(d[tr]-np.tensordot(w,P[:,tr],1),axis=1).mean()+l2*((w-1/len(P))**2).sum();return minimize(f,np.full(len(P),1/len(P)),method="Powell").x
def cross(names,rep=10):
    P=np.stack([S[s] for s in names]);R=[]
    for r in range(rep):
        h=np.random.default_rng(r).permutation(len(d))%5;g=np.zeros_like(d)
        for f in range(5): w=lad(P,np.flatnonzero(h!=f));g[h==f]=np.tensordot(w,P[:,h==f],1)
        R.append(err(g))
    return np.mean(R),lad(P,np.arange(len(d))).round(2)
L=list(S)
print("mean of all",round(err(sum(S.values())/len(S)),3))
for c in [L]+[[x for x in L if x!=y] for y in L]: e,w=cross(c,4);print("cross-fitted %.3f"%e,"without",[y for y in L if y not in c],"weights",w,flush=True)
