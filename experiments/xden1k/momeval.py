"""uiu, development only: integral ridge on first moments, three folds; block scales and ridge strength chosen by inner cross-validation on the training objects."""
import sys;A=sys.argv[1:];sys.argv=["fe.py"];from fe import *
k=(pt/dg*100)[:,None];com=lambda q:sg(nz(q)[:,None]*X);u=com(np.ones(len(b)));d=(z["com"]-u)*k;M=np.stack([np.load(f"mm/{i}.npy") for i in ids]).astype(np.float64)
bl={"geom":(0,32),"desc":(32,42),"mat":(42,46),"lift":(46,110),"dlift":(110,174),"hid":(174,206),"vol":(206,238)};p=238
for g in ("geom","mat","lift","hid","vol"):
    for s in (.5,1): bl[f"r_{g}_{s}"]=(p,p+384);p+=384
bl["r_all"]=(p,p+768);assert p+768==M.shape[2]
def gram(names): return {n:np.einsum("aif,bjf->aibj",M[:,:,slice(*bl[n])],M[:,:,slice(*bl[n])],optimize=True)/np.mean(np.einsum("aif,aif->a",M[:,:,slice(*bl[n])],M[:,:,slice(*bl[n])])) for n in names}
K=gram(bl);N=len(n)
def krr(Kc,tr,te,l): T=len(tr);A_=Kc[np.ix_(tr,range(3),tr,range(3))].reshape(3*T,3*T);return (Kc[np.ix_(te,range(3),tr,range(3))].reshape(3*len(te),3*T)@np.linalg.solve(A_+l*np.eye(3*T),d[tr].ravel())).reshape(-1,3)
err=lambda g,i=slice(None):np.linalg.norm(d[i]-g,axis=1).mean();E={s:(com(read(s))-u)*k for s in A}
def show2(nm,g): print(f"{nm:34s} err {err(g):.3f} corr_y {np.corrcoef(g[:,1],d[:,1])[0,1]:.3f}",*[f"| +{s} "+" ".join(f"{err(w*g+(1-w)*e):.3f}" for w in (.2,.35,.5)) for s,e in E.items()],flush=True)
print("uniform",err(0*d));[show2(s,e) for s,e in E.items()]
sets={**{n:[n] for n in bl},"linear all":["geom","mat","lift","dlift","hid","vol"],"rff all":[n for n in bl if n[:2]=="r_"],"geom rff":["geom","r_geom_0.5","r_geom_1"],"geom+hid":["geom","r_geom_0.5","r_geom_1","hid","r_hid_0.5","r_hid_1"],"everything":list(bl)}
B={}
for nm,L in sets.items():
    Kc=sum(K[x] for x in L)/len(L);g=np.zeros((N,3))
    for f in range(3):
        tr,te=np.flatnonzero(fold!=f),np.flatnonzero(fold==f);R=[]
        for l in (.01,.03,.1,.3,1,3,10):
            e=0
            for h in range(4): a=tr[np.arange(len(tr))%4!=h];c=tr[np.arange(len(tr))%4==h];e+=err(krr(Kc,a,c,l),c)
            R.append((e,l))
        g[te]=krr(Kc,tr,te,min(R)[1])
    B[nm]=g;show2(nm,g)
np.savez("momreg_oof.npz",**B)
