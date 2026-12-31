"""uiu, development only: other kernel forms for the weight fusion.  python mass_try.py <runs>"""
import sys,os;runs=sys.argv[1].split(",");sys.argv=["mass2.py","x"];import mass2 as M,numpy as np,multiprocessing as mp
F=M.F["xden"];ids=sorted((i for i in F if F[i]<3 and all(os.path.exists(f"weigh/xden/{r}/{i}.npz") for r in runs)),key=int);fold=np.array([F[i] for i in ids]);z=M.feats("xden",ids,runs);m=M.mass("xden",ids);y=m-z["lnv"];ds=np.array(["xden"]*len(ids))
def st(x,tr): x=x.reshape(len(ds),-1);return ((x-x[tr].mean(0))/(x[tr].std(0)+1e-9)).clip(-6,6)/np.sqrt(x.shape[1])
def dist(x): G=x@x.T;d=np.diag(G);return d[:,None]+d-2*G
def kern(tr,sp):
    K=0;D={}
    for t in sp.split("+"):
        k=1
        for a in t.split("*"):
            n,_,s=a.partition("@");s=float(s or 0);x=st(z[n],tr)
            if n not in D: D[n]=(x@x.T,dist(x))
            G,d=D[n];q=G if s==0 else np.exp(-d*s) if s>0 else 1/(1+d*(-s));k=k*(q/np.mean(np.diag(q)[tr]) if s==0 else q)
        K=K+k
    return K
def run(sp):
    out=np.zeros(len(y));L=(.01,.03,.1,.3,1,3,10)
    for f in range(3):
        te=np.flatnonzero(fold==f);tr=np.flatnonzero(fold!=f);K=kern(tr,sp);K=K/np.mean(np.diag(K)[tr]);P=np.ones((len(y),1));R=[]
        for l in L:
            e=0
            for sd in (0,1):
                h=np.random.default_rng(sd).permutation(len(tr))%5
                for j in range(5): e+=np.abs(y[tr[h==j]]-M.fit(K,P,y,tr[h!=j],tr[h==j],l)).sum()
            R.append((e,l))
        out[te]=M.fit(K,P,y,tr,te,min(R)[1])
    return sp,out
if __name__=="__main__":
    base="vm+vm@.5+emb+emb@1";S=[base,"desc+desc@.5+"+base,base+"+vm@.5*emb@1","vm+vm@.5+emb+emb@.3","vm+vm@.5+emb+emb@3","vm+vm@.2+vm@1+emb+emb@1","vm+emb+vm@.5*emb@.5","vm+emb+vm@.5*emb@.5*desc@.3","vm@-.5+vm+emb+emb@-1",base+"+hm@1+hp@1",base+"+txt+txt@.5+desc@.5",base+"+vm@.5*desc@.5+vm@.5*emb@1"]
    with mp.get_context("fork").Pool(7) as p: R=p.map(run,S,chunksize=1)
    A={}
    for sp,o in R: A[sp]=o;print("%.4f  folds %s  %s"%(np.abs(o-y).mean()," ".join("%.3f"%np.abs(o-y)[fold==f].mean() for f in range(3)),sp))
    print("mean of all %.4f"%np.abs(np.mean(list(A.values()),0)-y).mean())
