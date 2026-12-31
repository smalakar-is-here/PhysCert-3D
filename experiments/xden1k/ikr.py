"""uiu, development only: integral kernel regression.  A Gaussian-process density rho(x)=1+f(x) is observed only through linear functionals (centre of mass, second moments); kernels act on voxel features.
Library + experiments:  python ikr.py cache            -> mmc/voxels.npy (float32 standardised features of all development voxels)
                        python ikr.py run <spec file>  -> one line per kernel set and loss"""
import sys,os,json,time,hashlib;import numpy as np
AA=sys.argv[1:];sys.argv=["fe.py"];from fe import *
GR=dict(geom=(0,32),desc=(32,42),mat=(42,46),lift=(46,110),dlift=(110,174),hid=(174,206),vol=(206,238));kpc=pt/dg*100;N=len(n);cv=sg(X)/n[:,None];Xc=((X-cv[b])*kpc[b][:,None]).astype(np.float32);d=(z["com"]-cv)*kpc[:,None];os.makedirs("mmc",exist_ok=True);T0=time.time()
Rg=z["I"];tr3=np.einsum("nii->n",Rg)/2;S2t=(tr3[:,None,None]*np.eye(3)-Rg)*(kpc**2)[:,None,None]            # reference second moments about its own centre (percent of diagonal)^2
def cache():
    p="mmc/voxels.npy"
    if not os.path.exists(p):
        q=np.load("mm_stat.npz");V=np.lib.format.open_memmap("mmc/t.npy","w+",np.float16,(len(b),238))
        for j,i in enumerate(ids): V[o[j]:o[j+1]]=((np.load(f"ef/{i}.npy").astype(np.float32)-q["m"])/q["s"]).clip(-6,6)
        V.flush();os.replace("mmc/t.npy",p)
    return np.load(p,mmap_mode="r")
def coarse():                                                       # 2x2x2 cells: group index of every voxel, cell weights, cell centres (moments keep their exact first order)
    c=(b.astype(np.int64)<<15)|((w>>13)<<10)|((((w>>6)&63)>>1)<<5)|((w&63)>>1);u,g=np.unique(c,return_inverse=True);return g,np.bincount(g).astype(np.float32),(u>>15)
CG,CN,CB=coarse();CO=np.r_[0,np.cumsum(np.bincount(CB,minlength=N))]
def down(v):
    p=np.argsort(CG,kind="stable") if not np.all(np.diff(CG)>=0) else None;st=np.r_[0,np.cumsum(CN.astype(np.int64))[:-1]];out=np.empty((len(CN),v.shape[1]),np.float32)
    for k in range(0,v.shape[1],8): t=np.asarray(v[:,k:k+8],np.float32);out[:,k:k+8]=np.add.reduceat(t if p is None else t[p],st,0)/CN[:,None]
    return out
MODE=os.environ.get("MODE","C")
if MODE=="I":                                                       # inertia about the centroid along the principal axes of the uniform solid, relative change in %: also linear in f
    r=(X-cv[b]).astype(np.float64);r2=(r**2).sum(1);Iu=np.empty((N,3));Xc=np.empty((len(b),3),np.float32);d=np.empty((N,3));kv=pt[:,None]**0
    for j in range(N):
        a=slice(o[j],o[j+1]);q=r[a];Su=q.T@q/n[j];l,E=np.linalg.eigh(np.trace(Su)*np.eye(3)-Su);Iu[j]=l;g_=(r2[a][:,None]-(q@E)**2)/l-1;Xc[a]=g_*100
        dc=(z["com"][j]-cv[j]);Ir=z["I"][j]+(dc@dc)*np.eye(3)-np.outer(dc,dc);d[j]=(np.einsum("ik,ij,jk->k",E,Ir,E)/l-1)*100
XC=down(Xc)
def extra(name):                                                    # further per-voxel inputs, e.g. region answers: standardised on development voxels
    x=np.concatenate([np.load(f"{name}/{i}.npy") for i in ids]).astype(np.float32);return ((x-x.mean(0))/(x.std(0)+1e-6)).clip(-6,6)
def coarse_voxels():
    p="mmc/cells.npy"
    if not os.path.exists(p): np.save("mmc/tc.npy",down(cache()));os.replace("mmc/tc.npy",p)
    return np.load(p,mmap_mode="r")
EX={}
def objcols(nm):
    p=f"mmc/obj_{nm}.npy"                                           # not "mmc/<nm>.npy": "cells.npy" there is the cache of all 238 voxel features
    if not os.path.exists(p):
        if nm=="d28": v=np.stack([np.load(f"root/processed/xden/{i}/descriptors.npz")["values"] for i in ids]).astype(np.float32);v=((v-v.mean(0))/(v.std(0)+1e-6)).clip(-5,5)[CB]
        else: v=down(extra("cs"))
        np.save(p,v)
    return np.load(p,mmap_mode="r").astype(np.float32)
def cols(g):
    if g in ("d28","cells"): return objcols(g)
    if g in GR: return coarse_voxels()[:,slice(*GR[g])].astype(np.float32)
    nm,_,r=g.partition(":")
    if nm not in EX: EX[nm]=down(extra(nm))
    return EX[nm][:,slice(*map(int,r.split("-")))] if r else EX[nm]
def block(sp,seed=0):
    """'hid' linear; 'hid@1*1024' random Fourier features at inverse length 1; 'geom+hid@1*1024' on the joint space -> (N,3,F) first moments"""
    f="mmc/"+("c" if MODE=="C" else "i")+hashlib.md5(f"{sp}|{seed}".encode()).hexdigest()+".npy"
    if os.path.exists(f) and ":" not in sp: return np.load(f)
    gs,_,r=sp.partition("@");P=np.concatenate([cols(g)/np.sqrt(len(gs.split("+"))) for g in gs.split("+")],1)
    if r: sc,_,m=r.partition("*");m=int(m or 512);q=np.random.default_rng([seed,int(hashlib.md5(sp.encode()).hexdigest()[:6],16)]);W=q.normal(size=(P.shape[1],m)).astype(np.float32)*float(sc)/np.sqrt(P.shape[1]);ph=q.uniform(0,2*np.pi,m).astype(np.float32)
    M=[]
    for j in range(N): v=P[CO[j]:CO[j+1]];v=np.cos(v@W+ph)*np.sqrt(2/m) if r else v;M.append((XC[CO[j]:CO[j+1]]*CN[CO[j]:CO[j+1],None]).T@v/n[j])
    M=np.stack(M).astype(np.float32);np.save(f,M);return M
def gram(M): K=np.einsum("aif,bjf->aibj",M,M,optimize=True).astype(np.float64);return K/np.einsum("aiai->",K)*N
def fit(K,tr,te,l,loss="l1",y=None,it=12):
    y=d if y is None else y;T=len(tr);A=K[np.ix_(tr,range(3),tr,range(3))].reshape(3*T,3*T);B=K[np.ix_(te,range(3),tr,range(3))].reshape(3*len(te),3*T);D=np.full(3*T,l)
    for _ in range(it if loss=="l1" else 1): al=np.linalg.solve(A+np.diag(D),y[tr].ravel());r=np.linalg.norm((y[tr]-(A@al).reshape(-1,3)),axis=1);D=l*np.repeat(np.maximum(r,.3),3) if loss=="l1" else D
    return (B@al).reshape(-1,3)
err=lambda g,i=slice(None):np.linalg.norm(d[i]-g,axis=1).mean()
def oof(K,loss="l1",L=(.003,.01,.03,.1,.3,1,3),y=None):
    g=np.zeros((N,3));c=[]
    for f in range(3):
        tr,te=np.flatnonzero(fold!=f),np.flatnonzero(fold==f);R=[]
        for l in L: R.append((sum(np.linalg.norm(d[c]-fit(K,a,c,l,loss),axis=1).sum() for h in range(4) for a,c in [(tr[np.arange(len(tr))%4!=h],tr[np.arange(len(tr))%4==h])]),l))
        c.append(min(R)[1]);g[te]=fit(K,tr,te,c[-1],loss)
    return g,c
com_=(lambda q:(sg(nz(q)[:,None]*X)/1-cv)*kpc[:,None]) if MODE=="C" else (lambda q:sg(nz(q)[:,None]*Xc.astype(np.float64)))
if MODE=="I": err=lambda g,i=slice(None):np.abs(np.log((1+np.maximum(g,-80)/100)/(1+d[i]/100))).mean()
if __name__=="__main__":
    if AA[0]=="cache": cache();print("cached",len(b),"cells",coarse_voxels().shape)
    else:
        TR=com_(np.exp((lg(read("tree:e1"))+lg(read("tree:s2")))/2));print("trees mix %.4f uniform %.4f"%(err(TR),err(0*d)),*["%s %.4f"%(t,err(com_(read(t)))) for t in ("tree:e1","tree:s2","prism:tree")]);OUT={}
        for line in open(AA[1]).read().split("\n"):
            if not line.strip(): continue
            nm,_,sp=line.partition("=");K=sum(float(w or 1)*gram(block(s)) for s,_,w in (x.partition("^") for x in sp.split(",")))/sum(float(x.partition("^")[2] or 1) for x in sp.split(","))
            for loss in ("l2","l1") if MODE=="C" else ("l1",):
                g,c=oof(K,loss);OUT[f"{nm}|{loss}"]=g;print(f"{nm:28s} {loss} err {err(g):.4f} corr_y {np.corrcoef(g[:,1],d[:,1])[0,1]:.3f} ridge {c} | with trees",*[f"{err(w*g+(1-w)*TR):.4f}" for w in (.3,.5,.7)],f"{time.time()-T0:.0f}s",flush=True)
        np.savez(AA[1]+("" if MODE=="C" else ".I")+".npz",d=d,TR=TR,**OUT)
