"""uiu: final integral kernel model.  Trained on all development objects, predicts the offset of the centre of mass (% of the diagonal) for folds 3-4 from features only (no reference of them is read).
 [MODE=I] python ikr_conf.py <spec file> <name of the line> <out.npz> [check]      (MODE=I: change of the inertia about the centroid along the principal axes of the uniform solid, %)
Ridge strength: four-fold cross-validation on the development objects.  check: also re-predicts development objects through the confirmation code path and compares."""
import sys;AR=sys.argv[1:];sys.argv=["ikr.py","_"];from ikr import *;import glob;from scipy import ndimage
S_=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S_);from prism.preprocessing.voxelize import load_grid
FO=json.load(open(S_+"/configs/splits/object_folds.json"))["folds"]["xden"];CK="check" in AR;CI=ids[:25] if CK else sorted((i for i in FO if FO[i]>2),key=int);SP=dict((a.strip(),c) for a,_,c in (l.partition("=") for l in open(AR[0]).read().split("\n") if l.strip()))[AR[1]];st=np.load("mm_stat.npz");DS={}
def stats(nm):
    if nm not in DS: x=np.concatenate([np.load(f"{nm}/{i}.npy") for i in ids]).astype(np.float32);DS[nm]=(x.mean(0),x.std(0)+1e-6)
    return DS[nm]
G=[];
for i in CI:
    g=load_grid(f"root/processed/xden/{i}/grid.npz");w_=np.flatnonzero(ndimage.binary_fill_holes(g["solid"]));x=np.stack([w_//4096,(w_//64)%64,w_%64],1)+.5;c=x.mean(0);dgn=float(np.linalg.norm(g["extents"]));kk=float(g["pitch"])/dgn*100;xc=((x-c)*kk).astype(np.float32)
    if MODE=="I": q_=x-c;Su=q_.T@q_/len(w_);l_,E_=np.linalg.eigh(np.trace(Su)*np.eye(3)-Su);xc=((((q_**2).sum(1)[:,None]-(q_@E_)**2)/l_-1)*100).astype(np.float32)
    u,gi=np.unique(((w_>>13)<<10)|((((w_>>6)&63)>>1)<<5)|((w_&63)>>1),return_inverse=True);G.append((i,len(w_),gi,np.bincount(gi).astype(np.float32),xc))
def dn(v,gi,cn): return np.stack([np.bincount(gi,v[:,k],len(cn)) for k in range(v.shape[1])],1).astype(np.float32)/cn[:,None]
F0={};D28=np.stack([np.load(f"root/processed/xden/{i}/descriptors.npz")["values"] for i in ids]).astype(np.float32);DM,DS_=D28.mean(0),D28.std(0)+1e-6
def ocols(r,g):
    i,N_,gi,cn,xc=G[r]
    if g=="d28": return np.repeat(((np.load(f"root/processed/xden/{i}/descriptors.npz")["values"].astype(np.float32)-DM)/DS_).clip(-5,5)[None],len(cn),0)
    m,s=stats("cs");return dn(((np.load(f"cs/{i}.npy").astype(np.float32)-m)/s).clip(-6,6),gi,cn)
def ccols(r,gname):
    i,N_,gi,cn,xc=G[r];nm,_,rr=gname.partition(":")
    if gname in ("d28","cells"): return ocols(r,gname)
    if gname in GR: key=(i,"ef")
    else: key=(i,nm)
    if key not in F0:
        if key[1]=="ef": v=((np.load(f"ef/{i}.npy").astype(np.float32)-st["m"])/st["s"]).clip(-6,6)
        else: m,s=stats(nm);v=((np.load(f"{nm}/{i}.npy").astype(np.float32)-m)/s).clip(-6,6)
        F0[key]=dn(v,gi,cn)
    return F0[key][:,slice(*GR[gname])] if gname in GR else F0[key][:,slice(*map(int,rr.split("-")))] if rr else F0[key]
def cblock(sp,seed=0):
    gs,_,r=sp.partition("@");gs=gs.split("+");m=0
    if r: sc,_,m=r.partition("*");m=int(m or 512);q=np.random.default_rng([seed,int(hashlib.md5(sp.encode()).hexdigest()[:6],16)]);D_=sum(ccols(0,g).shape[1] for g in gs);W=q.normal(size=(D_,m)).astype(np.float32)*float(sc)/np.sqrt(D_);ph=q.uniform(0,2*np.pi,m).astype(np.float32)
    M=[]
    for k in range(len(G)): P=np.concatenate([ccols(k,g)/np.sqrt(len(gs)) for g in gs],1);P=np.cos(P@W+ph)*np.sqrt(2/m) if m else P;i,N_,gi,cn,xc=G[k];M.append((dn(xc,gi,cn)*cn[:,None]).T@P/N_)
    return np.stack(M).astype(np.float32)
Kd=Kc=0;tot=0
for x in SP.split(","):
    s,_,u=x.partition("^");u=float(u or 1);A=block(s);B=cblock(s);K=np.einsum("aif,bjf->aibj",A,A,optimize=True).astype(np.float64);sc=N/np.einsum("aiai->",K);Kd=Kd+u*K*sc;Kc=Kc+u*np.einsum("aif,bjf->aibj",B,A,optimize=True).astype(np.float64)*sc;tot+=u
    if CK: print(s,"largest block difference",np.abs(A[:25]-B).max(),"of",np.abs(A[:25]).max(),flush=True)
Kd/=tot;Kc/=tot;al=np.arange(N);L=(.003,.01,.03,.1,.3,1,3);cv_=[(sum(np.linalg.norm(d[c]-fit(Kd,a,c,l),axis=1).sum() for f in range(4) for a,c in [(al[al%4!=f],al[al%4==f])])/N,l) for l in L];l=min(cv_)[1];print("cv error by ridge",[(b_,round(a,3)) for a,b_ in cv_],"chosen",l)
T=3*N;A=Kd.reshape(T,T);D=np.full(T,l)
for _ in range(12): a_=np.linalg.solve(A+np.diag(D),d.ravel());r=np.linalg.norm(d-(A@a_).reshape(-1,3),axis=1);D=l*np.repeat(np.maximum(r,.3),3)
p=(Kc.reshape(3*len(CI),T)@a_).reshape(-1,3);np.savez(AR[2],ids=np.array(CI),p=p,ridge=l,spec=SP);print("IKR_FINAL",p.shape,"mean size",np.linalg.norm(p,axis=1).mean().round(3))
