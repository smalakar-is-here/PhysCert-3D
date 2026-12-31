"""uiu: fast scores (com_pct, inertia_log, l1; same definitions as PRISM) on the development folds from recv/dev.npz; mixtures as weighted geometric means, a = exponent of the mixture (a<1 pulls towards uniform).
 python fe.py tree:e1 net:e1_slot prism:tree ... [mix=0+1,0+2:0.7+0.3] [a=1,.9,.8] [pair=i-j]"""
import sys,os,numpy as np
z=np.load("recv/dev.npz");ids=[str(i) for i in z["ids"]];n=z["n"];o=np.r_[0,np.cumsum(n)];w=z["w"].astype(np.int64);fold=z["fold"];y=z["yraw"].astype(np.float64);com,I,pt,dg=(z[k].astype(np.float64) for k in ("com","I","pitch","diag"));b=np.repeat(np.arange(len(n)),n);X=np.stack([w//4096,(w//64)%64,w%64],1)+.5
sg=lambda v:np.add.reduceat(v,o[:-1],0);y=y/sg(y)[b];eI=np.linalg.eigvalsh(I);K=np.arange(len(n))
def nz(p): p=np.maximum(np.asarray(p,np.float64),0);return p/sg(p)[b]
def score(p):
    q=nz(p);c=sg(q[:,None]*X);r=X-c[b];xx=sg(q[:,None]*r*r);xy=sg(q*r[:,0]*r[:,1]);xz=sg(q*r[:,0]*r[:,2]);yz=sg(q*r[:,1]*r[:,2]);M=np.empty((len(n),3,3));M[:,0,0]=xx[:,1]+xx[:,2];M[:,1,1]=xx[:,0]+xx[:,2];M[:,2,2]=xx[:,0]+xx[:,1];M[:,0,1]=M[:,1,0]=-xy;M[:,0,2]=M[:,2,0]=-xz;M[:,1,2]=M[:,2,1]=-yz
    return np.stack([np.linalg.norm(c-com,axis=1)*pt/dg*100,np.abs(np.log(np.linalg.eigvalsh(M)/eI)).mean(1),sg(np.abs(q-y))],1)
def read(s):
    k,m=s.split(":",1);out=np.empty(len(b))
    if k=="net":
        q=np.load(f"recv/oof_{m}.npz");d={str(a):j for j,a in enumerate(q["ids"])};p,oo=q["p"],q["off"]
        for j,i in enumerate(ids): out[o[j]:o[j+1]]=p[oo[d[i]]:oo[d[i]+1]] if i in d else np.nan
        return out
    for j,i in enumerate(ids):
        if k=="tree": v=np.load(f"erun/{m}/{i}.npz")["q"]
        elif k=="vomp": v=10.**np.load(f"f40/{i}.npz")["vomp"][:,0].astype(float)
        elif k=="ask": v=np.exp(np.load(f"{m}/{i}.npy")[:,2].astype(float))
        elif k=="prism": q=np.load(f"prism_run/pred_{m}/{i}.npz");f=np.zeros(64**3);f[q["w"]]=q["q"];v=f[w[o[j]:o[j+1]]]
        out[o[j]:o[j+1]]=v
    return out
def pool(L,lam):
    c=np.concatenate([np.load(f"cid/{i}.npy") for i in ids]);k=np.r_[0,np.cumsum(np.bincount(b,minlength=len(n))*0+np.maximum.reduceat(c,o[:-1])+1)][b]+c;m=np.bincount(k,L)/np.maximum(np.bincount(k),1);return (1-lam)*L+lam*m[k]
def tilt(p,c1,it=12):
    """smallest Kullback-Leibler change of the unit-mass fields p that moves their centres of mass to c1 (voxel units): q ~ p exp(a.x), Newton steps on a, kept inside the object by a step limit"""
    p=nz(p);c0=sg(p[:,None]*X);x=X-c0[b];t=c1-c0;a=np.zeros((len(n),3));sc=np.sqrt(sg(p[:,None]*x*x)).max(1)
    for _ in range(it):
        e=(x*a[b]).sum(1);m=np.maximum.reduceat(e,o[:-1]);q=p*np.exp(e-m[b]);q/=sg(q)[b];c=sg(q[:,None]*x);r=x-c[b];H=np.stack([sg(q[:,None]*r*r[:,[j]]) for j in range(3)],1)+np.eye(3)[None]*1e-3*sc[:,None,None]**2;s=np.linalg.solve(H,(t-c)[...,None])[...,0];a+=s*np.minimum(1,1.5/(np.linalg.norm(s,axis=1)*sc+1e-9))[:,None]
    return q
def lg(p): return np.log(np.maximum(nz(p)*n[b],1e-6))
U=score(np.ones(len(b)));off=U[:,0]
def show(name,s): print(f"{name:52s} com %.3f inertia %.4f l1 %.4f"%tuple(s.mean(0)),"| off>5: %.2f 2-5: %.2f <2: %.2f"%tuple(s[m,0].mean() for m in (off>5,(off<=5)&(off>=2),off<2)),"| folds",*[f"{s[fold==f,0].mean():.3f}" for f in range(3)],flush=True)
def flip(d,k=20000): r=np.random.default_rng(0);t=np.abs((r.choice([-1.,1.],size=(k,len(d)))@d)/len(d));return ((t>=abs(d.mean())-1e-15).sum()+1)/(k+1)
if __name__=="__main__":
    A=sys.argv[1:];src=[a for a in A if ":" in a and "=" not in a];opt=dict(a.split("=",1) for a in A if "=" in a);show("uniform",U);Q=[read(s) for s in src];Ls=[lg(q) for q in Q];S={}
    for i,s in enumerate(src): S[str(i)]=score(Q[i]);show(f"[{i}] {s}",S[str(i)])
    al=[float(x) for x in opt.get("a","1").split(",")]
    for m in [x for x in opt.get("mix","").split(",") if x]:
        i,_,u=m.partition(":");i=[int(x) for x in i.split("+")];u=np.array([float(x) for x in u.split("+")]) if u else np.ones(len(i));u=u/u.sum();L=sum(a*Ls[j] for a,j in zip(u,i))
        for a in al: S[m if a==1 else f"{m}^{a}"]=v=score(np.exp(a*L));show(f"mix {m} a={a}",v)
    for m in [x for x in opt.get("pool","").split(",") if x]:
        i,_,l=m.partition("@");L=sum(Ls[int(j)] for j in i.split("+"))/len(i.split("+"));S[m]=v=score(np.exp(pool(L,float(l))));show(f"cell mean {i} weight {l}",v)
    for m in [x for x in opt.get("tilt","").split(",") if x]:        # tilt=<mixture>~<npz file>~<key>~<weight>: mixture moved to a weighted mean of its own centre and an object-level prediction (offsets in % of the diagonal)
        i,f,key,u=m.split("~");L=sum(Ls[int(j)] for j in i.split("+"))/len(i.split("+"));p0=nz(np.exp(L));cv=sg(X)/n[:,None];kk=(pt/dg*100)[:,None];c0=sg(p0[:,None]*X);t=cv+np.load(f)[key]/kk;S[m]=v=score(tilt(p0,(1-float(u))*c0+float(u)*t));show(f"tilt {i} {key} {u}",v)
    for p in [x for x in opt.get("pair","").split(",") if x]: i,j=p.split("-");d=S[i]-S[j];print("paired",p,"com %.3f p=%.4f  inertia %.4f p=%.4f"%(d[:,0].mean(),flip(d[:,0]),d[:,1].mean(),flip(d[:,1])))
