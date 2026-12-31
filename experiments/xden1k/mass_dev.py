"""uiu, development objects only (three folds): mass on XDen-1K.  PRISM's two-stage model (its own class, XDen-1K only) against models with region densities (X5/X7)."""
import sys,os,glob,json,numpy as np;A=sys.argv[1:];S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S);from scipy import ndimage
from prism.models.mass import TwoStageMassModel,cross_fit;from prism.evaluation.metrics import mass_statistics;from prism.preprocessing.voxelize import load_grid
from sklearn.linear_model import RidgeCV;from sklearn.gaussian_process.kernels import RBF
FO=json.load(open(S+"/configs/splits/object_folds.json"))["folds"]["xden"];ids=sorted((i for i in FO if FO[i]<3),key=int);R="root/processed/xden/";fold=np.array([FO[i] for i in ids]);p="mmc/mass_dev.npz"
if not os.path.exists(p):
    L=[]
    for i in ids:
        g=load_grid(f"{R}{i}/grid.npz");w=np.flatnonzero(ndimage.binary_fill_holes(g["solid"]));v=len(w)*float(g["pitch"])**3;a=np.load(f"af/{i}.npy");ld=a[:,1];f=np.load(f"f40/{i}.npz");e=np.load(f"{R}{i}/embedding.npz");dep=ndimage.distance_transform_edt(np.isin(np.arange(64**3),w).reshape(64,64,64)).ravel()[w]*float(g["pitch"])
        L.append(dict(lnv=np.log(v),desc=np.load(f"{R}{i}/descriptors.npz")["values"],m=np.log(json.load(open(f"{R}{i}/labels.json"))["mass_kg"]),ask=np.r_[np.log(np.exp(ld).mean()),ld.mean(),ld.std(),ld.max(),ld.min(),np.log(np.exp(ld)[dep<.0015].sum()+1)-np.log(len(w)),np.log(np.exp(ld)[dep<.004].sum()+1)-np.log(len(w))],hid=np.r_[a[0,-16:]],vomp=np.r_[f["vomp"][:,0].astype(float).mean(),np.log(10**(f["vomp"][:,0].astype(float)-3)).mean()],glob=f["glob"],photo=f["photo"],emb=e[e.files[0]].ravel() if len(e.files)==1 else e[[k for k in e.files if "photo" in k][0]].ravel()))
    np.savez(p,**{k:np.stack([np.asarray(x[k],float) for x in L]) for k in L[0]});print("embedding keys",e.files,[e[k].shape for k in e.files])
z=dict(np.load(p));y=z["m"]-z["lnv"]
def rep(n,q): s=mass_statistics(q,z["m"]);print(f"{n:44s} ALDE {np.abs(q-z['m']).mean():.3f} MAPE {s['mape']:.1f} median {s['median_ape']:.1f} MAE {s['mae_g']:.1f} g",flush=True);return np.abs(q-z["m"])
T=dict(descriptors=z["desc"],embedding=z["emb"],ln_volume=z["lnv"],dataset=np.array(["xden"]*len(ids)),ln_mass=z["m"],fold=fold);E={};E["prism"]=rep("PRISM two-stage",cross_fit(T,[0,1,2]))
rep("volume x mean region density (no training)",z["lnv"]+np.log(1000)+z["ask"][:,0]);rep("  same, one global factor",z["lnv"]+z["ask"][:,0]+np.median(y-z["ask"][:,0]))
sd=lambda x,tr:(x-x[tr].mean(0))/(x[tr].std(0)+1e-9)
def krr(bl,l1=True,L=(.03,.1,.3,1,3)):
    """sum of linear and RBF kernels over feature blocks; ridge by inner cross-validation; least absolute error through reweighting"""
    out=np.zeros(len(y))
    for f in range(3):
        tr,te=np.flatnonzero(fold!=f),np.flatnonzero(fold==f);K=0
        for x,sc in bl:
            x=sd(x.reshape(len(y),-1),tr)/np.sqrt(x.reshape(len(y),-1).shape[1]);G=x@x.T;q=np.diag(G);k=G if sc==0 else np.exp(-(q[:,None]+q-2*G)*sc);K=K+k/np.mean(np.diag(k)[tr])
        K=K/len(bl)
        def fit(a,c,l):
            mu=np.median(y[a]);D=np.full(len(a),l)
            for _ in range(10 if l1 else 1): al=np.linalg.solve(K[np.ix_(a,a)]+np.diag(D),y[a]-mu);r=np.abs(y[a]-mu-K[np.ix_(a,a)]@al);D=l*np.maximum(r,.05)*3
            return mu+K[np.ix_(c,a)]@al
        h=np.arange(len(tr))%5;l=min((sum(np.abs(y[tr[h==j]]-fit(tr[h!=j],tr[h==j],l)).sum() for j in range(5)),l) for l in L)[1];out[te]=fit(tr,te,l)
    return out
B=dict(desc=[(z["desc"],0),(z["desc"],.5)],ask=[(z["ask"],0),(z["ask"],.5)],hid=[(z["hid"],.5)],emb=[(z["emb"],0),(z["emb"],1.)],gp=[(z["glob"],1.),(z["photo"],1.)],vomp=[(z["vomp"],.5)]);D2=lambda *k:sum((B[x] for x in k),[])
for k in (("desc",),("desc","emb"),("desc","emb","gp"),("desc","ask"),("desc","ask","hid"),("desc","ask","emb"),("desc","ask","hid","emb","gp"),("desc","ask","hid","emb","gp","vomp")): E["+".join(k)]=rep("kernel "+"+".join(k),krr(D2(*k))+z["lnv"])
b="desc+ask+hid+emb+gp";d=E[b]-E["prism"];r=np.random.default_rng(0);t=np.abs(r.choice([-1.,1.],size=(20000,len(d)))@d);print("difference to PRISM in log error %.4f, sign-flip p %.5f"%(d.mean(),((t>=abs(d.sum())).sum()+1)/20001))
