"""uiu, development: low-dimensional gate.  p = sum_b sum_k c_bk h_k(t) v_b,  h_k: hat functions over the evidence t = ln(1+|offset named by the regions|) (or two evidences), c by ridge towards (1 for the mean of the trained members, 0 otherwise), Euclidean loss by reweighting.
 python gate2.py <cache.npz>"""
import sys,numpy as np,itertools
Q=np.load(sys.argv[1]);y=Q["y"];fo=Q["fold"];H=Q["hybrid"];N=len(y);E=lambda g:np.linalg.norm(y-g,axis=1);e0=E(H)
def flip(d,k=20000): r=np.random.default_rng(0);t=np.abs((r.choice([-1.,1.],size=(k,len(d)))@d)/len(d));return ((t>=abs(d.mean())-1e-15).sum()+1)/(k+1)
def hats(t,kn):
    kn=np.asarray(kn,float);return np.stack([np.interp(t,kn,np.eye(len(kn))[k]) for k in range(len(kn))],1)
def lin(B,y,tr,te,l,w0,it=15):
    """B: (N,P,3) design vectors; prior coefficients w0"""
    A=B[tr].transpose(0,2,1).reshape(-1,B.shape[1]);r_=y[tr].ravel()-A@w0;w=np.zeros(len(w0));sc=np.mean((B[tr]**2).sum(2),0)+1e-9
    for _ in range(it): r=np.linalg.norm((r_-A@w).reshape(-1,3),axis=1);W=np.repeat(1/np.maximum(r,.3),3);w=np.linalg.solve((A*W[:,None]).T@A+np.diag(l*len(tr)*sc.mean()*.3*np.ones(len(w0))),(A*W[:,None]).T@r_)
    return np.einsum("npk,p->nk",B[te],w+w0),w+w0
def cv(B,w0,L=(.001,.01,.03,.1,.3,1.,3.)):
    g=np.zeros_like(y);c=[]
    for f in range(3):
        tr,te=np.flatnonzero(fo!=f),np.flatnonzero(fo==f);h=np.random.default_rng(0).permutation(len(tr))%5;R=[(sum(np.linalg.norm(y[tr[h==q]]-lin(B,y,tr[h!=q],tr[h==q],l,w0)[0],axis=1).sum() for q in range(5)),l) for l in L];l=min(R)[1];g[te],w=lin(B,y,tr,te,l,w0);c.append((l,w.round(2)))
    return g,c
def show(nm,g,c=None):
    s=E(g);print(f"{nm:58s} {s.mean():.3f} | to hybrid {(s-e0).mean():+.3f} p {flip(s-e0):.4f} | folds",*["%.3f"%s[fo==f].mean() for f in range(3)],flush=True)
    if c and "-v" in sys.argv: [print("      ",x) for x in c]
M=dict(E=np.mean([Q[k] for k in ("tree:e1","sum5")],0),E3=np.mean([Q[k] for k in ("tree:e1","sum5","net:pE")],0),S=np.mean([H,(Q["sum5"]+Q["baseS"])/2],0),S4=np.mean([Q["tree:s2"],Q["prism:tree"],Q["prism:neural"],(Q["sum5"]+Q["baseS"])/2],0),S5=np.mean([Q["tree:s2"],Q["prism:tree"],Q["prism:neural"],Q["net:pS"],(Q["sum5"]+Q["baseS"])/2],0))
print(N,"objects, uniform %.3f hybrid %.3f"%(E(0*y).mean(),e0.mean()))
for nm,m in M.items():
    show(nm+" members",m);t=np.log1p(np.linalg.norm(Q["R0.5"],axis=1));tm=np.log1p(np.linalg.norm(m,axis=1));R=Q["R0.5"];R3=Q["R0.3"]
    def des(vs,h): return np.concatenate([v[:,None]*h[:,:,None] for v in vs],1)
    one=np.ones((N,1));k3=(0,1.2,2.6);k4=(0,.7,1.5,2.6)
    show(nm+" constant m",*cv(des([m],one),np.array([1.])));show(nm+" constant m,R",*cv(des([m,R],one),np.array([1.,0])))
    for kn,kk in ((k3,"3 knots"),(k4,"4 knots")): h=hats(t,kn);P=len(kn);show(nm+" gate |R| "+kk,*cv(des([m,R],h),np.r_[np.ones(P),np.zeros(P)]))
    h=np.concatenate([hats(t,k3),hats(tm,k3)[:,1:]],1);P=h.shape[1];show(nm+" gate |R|+|m|",*cv(des([m,R],h),np.r_[np.ones(3),0,0,np.zeros(P)]))
    h=hats(t,k3);show(nm+" gate |R|, m only",*cv(des([m],h),np.ones(3)))
