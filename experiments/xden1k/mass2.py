"""uiu: mass from geometry, image embedding and the weight answers of a frozen vision-language model (amendment X8).
 python mass2.py dev [runs]          XDen-1K development objects, three folds: prompts, features, loss
 python mass2.py lock <spec.json>    writes locked_mass/LOCK.json (SHA-256 of the spec, this script and every input feature); no mass of a weighed object is read
 python mass2.py score               PRISM's five folds on XDen-1K, ALLSIDES and YCB, once"""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[_k]='1'
import sys,glob,json,time,hashlib,multiprocessing,numpy as np;S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S);from scipy import ndimage
from prism.models.mass import TwoStageMassModel,cross_fit;from prism.evaluation.metrics import mass_statistics
F=json.load(open(S+"/configs/splits/object_folds.json"))["folds"];LM="locked_mass_dry" if os.environ.get("DRY")=="1" else "locked_mass";SETS=("xden","allsides","ycb");REP=dict(xden=(76,42,29,.38),allsides=(252,59,41,.50),ycb=(107,61,39,.50))
sha=lambda p:hashlib.sha256(open(p,"rb").read()).hexdigest()
import re
WORDS=dict(metal="steel|metal|iron|alumin|brass|copper|zinc|chrome|alloy|bronze",plastic="plastic|pvc|abs|nylon|acrylic|resin|vinyl|polymer|polyprop|polyeth",rubber="rubber|silicone",wood="wood|bamboo|cork|mdf",glass="glass|crystal",ceramic="ceramic|porcelain|stone|clay|marble|concrete|terracotta|plaster",textile="fabric|cotton|leather|textile|plush|polyester|wool|felt|cloth|suede|canvas",paper="paper|cardboard|carton|carboard",foam="foam|sponge|styro",content="food|powder|liquid|water|oil|filled|full|contents|cream|soap|sauce|juice|tablet|pill|capsule|gel",electric="electronic|batter|circuit|motor|cable|led",solid='"inside": "[^"]*solid',hollow='"inside": "[^"]*hollow',empty="empty")
def words(ds,i,runs):
    """indicator of material and content words in the text answers (fixed word lists, written before any answer on a weighed object existed)"""
    t=[open(f"weigh/{ds}/{r}/{i}.txt").read().lower() for r in runs if os.path.exists(f"weigh/{ds}/{r}/{i}.txt")];return np.array([np.mean([bool(re.search(w,x)) for x in t]) if t else 0. for w in WORDS.values()])
def feats(ds,ids,runs):
    """inputs only"""
    ME=json.load(open("weigh_meta.json"))[ds];E=None if ds=="xden" else np.load(f"emb_w/{ds}.npz");L=[];ix={} if E is None else {str(a):k for k,a in enumerate(E["ids"])}
    for i in ids:
        v=np.log(ME[i][3]*1e-6);W=[np.load(f"weigh/{ds}/{r}/{i}.npz") for r in runs];g=np.stack([w["g"][:3] for w in W]);w=np.log(np.clip(g[:,0],.2,2e5)/1000)-v;w=np.where(np.isfinite(w),w,np.nan);w=np.where(np.isnan(w),np.nanmean(w) if np.isfinite(w).any() else 6.2,w).clip(1.6,10);rg=np.nanmean(np.log((g[:,2]/g[:,1].clip(.1)).clip(1,100))) if np.isfinite(g[:,1:]).all(1).any() else 1.;x=np.array(sorted(ME[i][:3]))
        if E is None: z=np.load(f"root/processed/xden/{i}/embedding.npz");e=z["photo"] if "photo" in z.files else z["render"]
        else: e=E["render"][ix[i]]
        H_=[w_["h"].astype(np.float32) for w_ in W if "h" in w_.files];h=np.stack(H_) if H_ else np.zeros((1,4,8),np.float32);L.append(dict(txt=words(ds,i,runs),lnv=v,desc=np.load(f"root/processed/{ds}/{i}/descriptors.npz")["values"],vl=w,vm=np.r_[w.mean(),w.std(),rg,v,np.log(x.prod()*1e-6)-v,np.log(x)],emb=e.ravel(),h24=h[:,0].mean(0),h1=h[:,1].mean(0),hm=h[:,2].mean(0),hp=h[:,3].mean(0)))
    return {k:np.stack([np.asarray(a[k],float) for a in L]) for k in L[0]}
DRY=os.environ.get("DRY")=="1"
def mass(ds,ids):
    """natural log of the mass in kg.  DRY=1 (test of the scoring path): no label is read; a synthetic mass from the volume and a random density is returned"""
    if DRY: v=json.load(open("weigh_meta.json"))[ds];r=np.random.default_rng(len(ids));return np.array([np.log(v[i][3]*1e-6) for i in ids])+r.normal(6.,.6,len(ids))
    f=lambda i:next(p for p in (f"root/processed/{ds}/{i}/labels.json",f"confroot/processed/{ds}/{i}/labels.json") if os.path.exists(p));return np.array([np.log(json.load(open(f(i)))["mass_kg"]) for i in ids])
def gram(z,tr,bl,ds):
    """sum of kernels; a block is (feature group, inverse squared length | 0 = linear, weight); 'vm@.5*emb@.5' is a product of Gaussian kernels: the answer counts differently for objects that look different"""
    K=0;G_c={}
    def one(k,sc):
        if k not in G_c: x=z[k].reshape(len(ds),-1);x=((x-x[tr].mean(0))/(x[tr].std(0)+1e-9)).clip(-6,6)/np.sqrt(x.shape[1]);G_c[k]=x@x.T
        G=G_c[k];d=np.diag(G);return G if sc==0 else np.exp(-(d[:,None]+d-2*G)*sc)
    for k,sc,wt in bl:
        if "*" in k: k_=np.prod([one(a.split("@")[0],float(a.split("@")[1])) for a in k.split("*")],0)
        else: k_=one(k,sc)
        K=K+wt*k_/np.mean(np.diag(k_)[tr])
    return K/sum(b[2] for b in bl)
from scipy.linalg import cho_factor,cho_solve
def fit(K,P,y,a,c,l,l1=True):
    """least-absolute-error kernel regression by reweighting; columns of P (data-set offsets, slope of the weight answer) are nearly unpenalised"""
    D=np.full(len(a),l);Pa=P[a];J=1e-4*np.eye(P.shape[1])
    Ka=K[np.ix_(a,a)];ii=np.arange(len(a))
    for _ in range(12 if l1 else 1):
        A=Ka.copy();A[ii,ii]+=D;c_=cho_factor(A,lower=True,overwrite_a=True,check_finite=False);HP=cho_solve(c_,np.c_[Pa,y[a]],check_finite=False);be=np.linalg.solve(Pa.T@HP[:,:-1]+J,Pa.T@HP[:,-1]);al=HP[:,-1]-HP[:,:-1]@be;r=np.abs(y[a]-Pa@be-Ka@al);D=l*np.maximum(r,.05)*3
    return P[c]@be+K[np.ix_(c,a)]@al
def krr(z,y,ds,tr,te,bl,l1=True,L=(.01,.03,.1,.3,1,3,10,30),nin=5,seed=0,off=None,inner=False):
    """ridge strength from inner folds of the training objects; off: weight answer as an extra linear term.  inner=True also returns the inner-fold predictions of the training objects"""
    P=np.stack([(ds==s).astype(float) for s in sorted(set(ds[tr]))]+([] if off is None else [off-off[tr].mean()]),1);K=gram(z,tr,bl,ds);h=np.random.default_rng(seed).permutation(len(tr))%nin;R=[]
    for l in L:
        q=np.zeros(len(tr))
        for j in range(nin): q[h==j]=fit(K,P,y,tr[h!=j],tr[h==j],l,l1)
        R.append((np.abs(y[tr]-q).sum(),l,q))
    _,l,q=min(R,key=lambda r:r[0]);p=fit(K,P,y,tr,te,l,l1);return (p,q) if inner else p
def _one(a):
    f,n,target,seed=a;z,y,ds,fold,cand=G_;bl,o,w=cand[n];te=np.flatnonzero((fold==f)&(ds==target));tr=np.flatnonzero((fold!=f)&((ds==target)|(w=="all")));p,q=krr(z,y,ds,tr,te,[tuple(b) for b in bl],off=z["vm"][:,0] if o else None,inner=True,seed=seed);m=ds[tr]==target;return f,n,float(np.abs(y[tr][m]-q[m]).mean()),p
def nested(z,y,ds,fold,cand,target,seed=0,top=1):
    """for every outer fold: the candidate (blocks, offset 0|1, data sets used for training: 'all' or 'own') with the lowest inner-fold error on the target set's training objects (top>1: mean of the best ones); nothing of the held-out fold is used"""
    global G_;G_=(z,y,ds,fold,cand);out=np.full(len(y),np.nan);pick=[];J=[(f,n,target,seed) for f in sorted(set(fold[ds==target])) for n in cand]
    with multiprocessing.get_context("fork").Pool(int(os.environ.get("NP","7"))) as P: R=P.map(_one,J,chunksize=1)
    for f in sorted(set(fold[ds==target])): r=sorted([x for x in R if x[0]==f],key=lambda x:x[2])[:top];out[(fold==f)&(ds==target)]=np.mean([x[3] for x in r],0);pick.append((int(f),[(x[1],round(x[2],3)) for x in r]))
    return out,pick,{n:np.concatenate([x[3] for x in sorted(R,key=lambda x:x[0]) if x[1]==n]) for n in cand}
def cv(z,y,ds,fold,bl,**k):
    out=np.zeros(len(y))
    for f in sorted(set(fold)): te=np.flatnonzero(fold==f);out[te]=krr(z,y,ds,np.flatnonzero(fold!=f),te,bl,**k)
    return out
def rep(n,p,m): s=mass_statistics(p,m);print(f"{n:52s} ALDE {np.abs(p-m).mean():.3f} MAPE {s['mape']:.1f} median {s['median_ape']:.1f} MAE {s['mae_g']:.1f} g",flush=True);return np.abs(p-m)
def flip(d,k=20000,seed=0): r=np.random.default_rng(seed);t=np.concatenate([np.abs(r.choice([-1.,1.],size=(5000,len(d)))@d) for _ in range(k//5000)]);return float(((t>=abs(d.sum())*(1-1e-9)).sum()+1)/(k+1))
B=dict(txt=[("txt",0,1),("txt",.5,1)],desc=[("desc",0,1),("desc",.5,1)],vm=[("vm",0,1),("vm",.5,1)],vl=[("vl",0,1),("vl",.5,1)],emb=[("emb",0,1),("emb",1.,1)],h24=[("h24",1.,1)],h1=[("h1",1.,1)],hm=[("hm",1.,1)],hp=[("hp",1.,1)]);blk=lambda s:sum((B[x] for x in s.split("+")),[])
if __name__=="__main__" and sys.argv[1]=="dev":
    runs=(sys.argv[2] if len(sys.argv)>2 else "0,2,1,3").split(",");ids=sorted((i for i in F["xden"] if F["xden"][i]<3 and all(os.path.exists(f"weigh/xden/{r}/{i}.npz") for r in runs)),key=int);fold=np.array([F["xden"][i] for i in ids]);z=feats("xden",ids,runs);m=mass("xden",ids);y=m-z["lnv"];ds=np.array(["xden"]*len(ids));print(len(ids),"objects");R={}
    T=dict(descriptors=z["desc"],embedding=z["emb"],ln_volume=z["lnv"],dataset=ds,ln_mass=m,fold=fold);R["prism"]=rep("PRISM two-stage",cross_fit(T,[0,1,2]),m)
    for k,r in enumerate(runs): rep(f"weight answer, run {r}, untrained",z["vl"][:,k]+z["lnv"],m)
    a=z["vm"][:,0];rep("mean of the runs, untrained",a+z["lnv"],m);rep("  same, one factor",a+z["lnv"]+np.median(y-a),m);print("correlation of log bulk density",np.corrcoef(a,y)[0,1].round(3))
    for s in ("vm","vm+vl","desc+vm","desc+vm+emb","desc+vm+h24","desc+vm+emb+h24","desc+vm+emb+h24+h1","desc+vm+emb+h24+hm","desc+vm+emb+h24+hm+hp"):
        for off in (0,1): R[s+f"|{off}"]=rep(f"kernel {s} offset {off}",cv(z,y,ds,fold,blk(s),off=a if off else None)+z["lnv"],m)
    best=min((v.mean(),k) for k,v in R.items() if k!="prism")[1];d=R[best]-R["prism"];print("best",best,"difference to PRISM %.4f, p %.5f"%(d.mean(),flip(d)))
if __name__=="__main__" and sys.argv[1]=="lock":
    assert not os.path.exists(LM+"/LOCK.json");sp=json.load(open(sys.argv[2]));os.makedirs(LM,exist_ok=True);H={};n={}
    for s in SETS:
        ids=[i for i in F[s] if os.path.exists(f"root/processed/{s}/{i}/descriptors.npz")];n[s]=len(ids)
        for i in ids:
            for p in [f"weigh/{s}/{r}/{i}.npz" for r in sp["runs"]]+[q for q in (f"weigh/{s}/{r}/{i}.txt" for r in sp["runs"]) if os.path.exists(q)]+[f"root/processed/{s}/{i}/descriptors.npz"]+([f"root/processed/xden/{i}/embedding.npz"] if s=="xden" else []): H[p]=sha(p)
        H["weigh_meta.json"]=sha("weigh_meta.json")
        if s!="xden": H[f"emb_w/{s}.npz"]=sha(f"emb_w/{s}.npz")
    json.dump(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),spec=sp,n=n,code={p:sha(p) for p in ("mass2.py",sys.argv[2])},rules="ALDE against the PRISM rerun, paired two-sided sign flip with 200,000 draws, Holm over three data sets; win = below PRISM's reported ALDE and adjusted p < .05",files=H),open(LM+"/LOCK.json","w"),indent=0);print("LOCK",n,sha(LM+"/LOCK.json"))
if __name__=="__main__" and sys.argv[1]=="score":
    assert not os.path.exists(LM+"/RESULT.json"),"already scored";K=json.load(open(LM+"/LOCK.json"));sp=K["spec"];assert all(sha(p)==h for p,h in list(K["files"].items())+list(K["code"].items())),"a locked file changed";Z=[];I=[]
    for s in SETS: ids=sorted(i for i in F[s] if os.path.exists(f"root/processed/{s}/{i}/descriptors.npz"));I+=[(s,i) for i in ids];Z.append(feats(s,ids,sp["runs"]))
    z={k:np.concatenate([a[k] for a in Z]) for k in Z[0]};ds=np.array([s for s,_ in I]);m=np.concatenate([mass(s,[i for t,i in I if t==s]) for s in SETS]);fold=np.array([F[s][i] for s,i in I]);y=m-z["lnv"];T=dict(descriptors=z["desc"],embedding=z["emb"],ln_volume=z["lnv"],dataset=ds,ln_mass=m,fold=fold);P=dict(PRISM=cross_fit(T,[0,1,2,3,4]),untrained=z["vm"][:,0]+z["lnv"]);PK={}
    for k,c in [("ours",sp["cand"])]+list(sp.get("ablations",{}).items()):
        P[k]=np.full(len(y),np.nan)
        for s in SETS: q,pk,_=nested(z,y,ds,fold,c,s,top=sp.get("top",1) if k=="ours" else sp.get("top_ablation",1));P[k][ds==s]=(q+z["lnv"])[ds==s];PK[k+"|"+s]=pk
        assert np.isfinite(P[k]).all()
    O=dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),lock=sha(LM+"/LOCK.json"),reported_by_PRISM={k:dict(zip(("mae_g","mape","median_ape","alde"),v)) for k,v in REP.items()},stats={},tests=[],picked=PK);E={k:np.abs(p-m) for k,p in P.items()};rg=np.random.default_rng(20261225)
    for s in SETS:
        q=ds==s;O["stats"][s]={k:mass_statistics(p[q],m[q]) for k,p in P.items()};d=(E["ours"]-E["PRISM"])[q];t=0;D=200000
        for _ in range(D//5000): t+=int((np.abs((rg.integers(0,2,(5000,len(d)))*2-1)@d)>=abs(d.sum())*(1-1e-9)).sum())
        O["tests"].append(dict(set=s,n=int(q.sum()),ours=float(E["ours"][q].mean()),rerun=float(E["PRISM"][q].mean()),reported=REP[s][3],diff=float(d.mean()),ci=np.quantile(d[rg.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975]).tolist(),better=int((d<0).sum()),p=(t+1)/(D+1)))
    c=0
    for k,x in enumerate(sorted(O["tests"],key=lambda x:x["p"])): c=max(c,min(1,x["p"]*(3-k)));x["p_holm"]=c;x["win"]=bool(x["ours"]<x["reported"] and x["diff"]<0 and c<.05)
    np.savez(LM+"/scores.npz",ds=ds,ids=np.array([i for _,i in I]),fold=fold,ln_mass=m,**{"p_"+k:v for k,v in P.items()});json.dump(O,open(LM+"/RESULT.json","w"),indent=1)
    for s in SETS: print(s,{k:[round(v[a],3) for a in ("mae_g","mape","median_ape","alde")] for k,v in O["stats"][s].items()})
    for x in O["tests"]: print(json.dumps(x))

if __name__=="__main__" and sys.argv[1]=="nest":                       # development: nest <runs> <cand.json> [top]
    runs=sys.argv[2].split(",");C=json.load(open(sys.argv[3]));top=[int(t) for t in (sys.argv[4] if len(sys.argv)>4 else "1").split(",")];ids=sorted((i for i in F["xden"] if F["xden"][i]<3 and all(os.path.exists(f"weigh/xden/{r}/{i}.npz") for r in runs)),key=int);fold=np.array([F["xden"][i] for i in ids]);z=feats("xden",ids,runs);m=mass("xden",ids);y=m-z["lnv"];ds=np.array(["xden"]*len(ids));T=dict(descriptors=z["desc"],embedding=z["emb"],ln_volume=z["lnv"],dataset=ds,ln_mass=m,fold=fold);H=rep(f"PRISM two-stage ({len(ids)} objects)",cross_fit(T,[0,1,2]),m)
    for k,c in C.items():
        for t in top:
            q,pk,A=nested(z,y,ds,fold,c,"xden",top=t);e=rep(f"nested {k}, best {t}",q+z["lnv"],m);print("   difference %.4f p %.5f"%((e-H).mean(),flip(e-H)),pk,flush=True)
        od=np.argsort(fold,kind="stable");[print("   %-34s ALDE %.3f"%(n,np.abs(a+z["lnv"][od]-m[od]).mean())) for n,a in A.items()]
