"""uiu, development: gated fusion of object-level balance-point predictions.  d(o) = m(o) + sum_b g_b(z_o) v_b(o),  v_b: offsets (vectors) given by several predictors and by the region answers,
g_b ~ GP over rotation-invariant evidence z (density contrast named by the vision-language model, sizes and agreement of the offsets), m: mean of the trained predictors.
Matrix-valued kernel K(o,o') = sum_b k(z,z') v_b(o) v_b(o')^T, Euclidean loss by reweighting.  python gate.py <answers tag> <E|S> [out.npz]"""
import sys,json;AR=sys.argv[1:];sys.argv=["fe.py"];from fe import *
from scipy import ndimage;import glob
def region_fields(tag,J,lam=3.):
    """per-voxel log density named by the region answers, distance weighted (not normalised)"""
    out={}
    for j in J:
        q=np.load(f"ans/{tag}/{ids[j]}.npz");D=q["d"].copy();D=np.where(np.isnan(D),np.nanmedian(D) if np.isfinite(D).any() else 1,D).clip(.02,12);W=w[o[j]:o[j+1]];e,a=q["e"],q["a"].astype(int);S=np.stack([ndimage.distance_transform_edt((lambda t:(t.__setitem__(e[a==g],False),t)[1])(np.ones(64**3,bool)).reshape((64,)*3)).ravel()[W] for g in range(len(D))],1);u=np.exp(-(S-S.min(1,keepdims=True))/lam);u/=u.sum(1,keepdims=True);out[j]=(u@np.log(D),float(np.nan_to_num(q["g"][0],nan=.3)),D,np.bincount(a,minlength=len(D))/len(a))
    return out
kv=pt/dg*100;cv=sg(X)/n[:,None];d=(z["com"]-cv)*kv[:,None]
offs=lambda p:(sg(nz(p)[:,None]*X)-cv)*kv[:,None]
def evidence(R,J,base):
    Z=[]
    for r,j in enumerate(J):
        l,h,D,ar=R[j];X_=X[o[j]:o[j+1]];s=np.sort(np.ptp(X_,0)+1)[::-1];P=base["R"][r];T=base["m"][r];nP,nT=np.linalg.norm(P),np.linalg.norm(T);p=np.exp(l);Z.append([l.std(),np.log(p.mean()),(p>4).mean(),(ar*(D>4)).sum(),np.log(D.max()/D.min()),h,np.log1p(nP),np.log1p(nT),P@T/(nP*nT+1e-6),np.log1p(np.linalg.norm(P-T)),np.log(s[1]/s[0]),np.log(s[2]/s[0]),np.log(n[j]/s.prod()),np.log(dg[j])])
    return np.array(Z)
def gram(Zs,V,ell,c=1.):
    """Zs: standardised evidence; V: (B,N,3)"""
    k=np.exp(-((Zs[:,None]-Zs[None])**2).mean(-1)/(2*ell**2))+c;return sum(np.einsum("ab,ai,bj->aibj",k,v,v)/np.mean((v**2).sum(1)) for v in V)/len(V)
def fit(K,y,tr,te,l,it=12):
    T=len(tr);A=K[np.ix_(tr,range(3),tr,range(3))].reshape(3*T,-1);B=K[np.ix_(te,range(3),tr,range(3))].reshape(3*len(te),-1);D=np.full(3*T,l)
    for _ in range(it): al=np.linalg.solve(A+np.diag(D),y[tr].ravel());r=np.linalg.norm(y[tr]-(A@al).reshape(-1,3),axis=1);D=l*np.repeat(np.maximum(r,.3),3)
    return (B@al).reshape(-1,3)
def cvfit(Ks,y,fo,L=(.03,.1,.3,1,3,10)):
    """outer: PRISM's folds; kernel width and ridge from four inner folds"""
    g=np.zeros_like(y);c=[]
    for f in range(3):
        tr,te=np.flatnonzero(fo!=f),np.flatnonzero(fo==f);h=np.random.default_rng(0).permutation(len(tr))%4;R=[(sum(np.linalg.norm(y[tr[h==q]]-fit(K,y,tr[h!=q],tr[h==q],l),axis=1).sum() for q in range(4)),k,l) for k,K in enumerate(Ks) for l in L];_,k,l=min(R);c.append((k,l));g[te]=fit(Ks[k],y,tr,te,l)
    return g,c
if __name__=="__main__":
    tag,track=AR[:2];J=[j for j in range(len(n)) if os.path.exists(f"ans/{tag}/{ids[j]}.npz")];fo=fold[J];R=region_fields(tag,J);pR=np.ones(len(b))
    for j in J: l=R[j][0];pR[o[j]:o[j+1]]=np.exp(l-l.max())
    H=offs(np.exp((lg(read("prism:tree"))+lg(read("prism:neural")))/2))[J];y=d[J];SR=dict(E=["tree:e1","net:pE"],S=["tree:s2","prism:tree","prism:neural","net:pS"])[track];T=[offs(read(s))[J] for s in SR];C=np.load("ikr1.txt.npz")["sum5|l1"][J]
    if track=="S": C=(C+np.load("ikr4.txt.npz")["base5+S+hid.d28|l1"][J])/2
    V=T+[C];m=np.mean(V,0);bs=dict(R=offs(pR)[J],m=m);R5=offs(np.sqrt(pR))[J];E_=lambda g:np.linalg.norm(y-g,axis=1);e0=E_(H);print(tag,track,len(J),"objects | uniform %.3f hybrid %.3f mean of members %.3f"%(E_(0*y).mean(),e0.mean(),E_(m).mean()),*["%s %.3f"%(s,E_(t).mean()) for s,t in zip(SR+["kernel"],V)])
    Z=evidence(R,J,bs);Zs=((Z-Z.mean(0))/(Z.std(0)+1e-9)).clip(-4,4);nm=["std ln d","ln mean d","metal vol","metal area","contrast","hollow","|R|","|m|","cos","|R-m|","b/a","c/a","fill","size"]
    def go(name,vs,cols=None,ells=(.5,1.,2.)):
        zz=Zs if cols is None else Zs[:,cols];g,c=cvfit([gram(zz,vs,e) for e in ells],y-m,fo);p=m+g;s=E_(p);print(f"{name:40s} {s.mean():.3f} | to hybrid {(s-e0).mean():+.3f} p {flip(s-e0):.4f} | folds",*["%.3f"%s[fo==f].mean() for f in range(3)],"|",c,flush=True);return p
    OUT=dict(m=m,R=bs["R"],d=y);OUT["R"]=bs["R"]
    OUT["g1"]=go("gate on regions - mean",[bs["R"]-m]);OUT["g2"]=go("gate on regions, mean",[bs["R"],m]);OUT["g3"]=go("gate on regions, half, mean",[bs["R"],R5,m]);OUT["g4"]=go("gate on regions, half, every member",[bs["R"],R5]+V);OUT["c0"]=go("constant weights (no gate)",[bs["R"],m],ells=(1e3,));OUT["g5"]=go("gate, answers only as evidence",[bs["R"],m],list(range(6)));OUT["g0"]=go("gate without region offsets",[m]+V)
    if len(AR)>2: np.savez(AR[2],ids=np.array([ids[j] for j in J]),Z=Z,**OUT)
