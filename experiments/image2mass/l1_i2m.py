"""uiu (run in ~/physcert3d_paper2/xden, which holds mass2.py and the parsed answers): level 1 of PROTOCOL_I2M.md.
 python l1_i2m.py dev <runs> [top list]     nested five-fold test on the catalog sample (groups never split), no household file is read
 python l1_i2m.py lock <spec.json>          fit on the whole sample, write household predictions and their hash (no weight read)
 python l1_i2m.py score <truth.json>        once: published predictions against ours"""
import os,sys,re,json,hashlib,time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import numpy as np;A=sys.argv[1:];sys.argv=["x"];import mass2 as M;I="../i2m/";S="../sota/";K=["siglip","clip","dino"];nrm=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9);LK=I+"locked/"
def answers(ds,ids,runs,cm):
    """answers in ln(kg / box volume), spread, range, size; words of the text"""
    L=[]
    for i,c in zip(ids,cm):
        v=np.log(np.prod(np.maximum(c,.1))*1e-6);W=np.stack([np.load(f"weigh/{ds}/{r}/{i}.npz")["g"][:3] for r in runs]);w=np.log(np.clip(W[:,0],.2,2e5)/1000)-v;w=np.where(np.isfinite(w),w,np.nan);w=np.where(np.isnan(w),np.nanmean(w) if np.isfinite(w).any() else 5.,w).clip(0,10);rg=np.nanmean(np.log((W[:,2]/W[:,1].clip(.1)).clip(1,100))) if np.isfinite(W[:,1:]).all(1).any() else 1.
        x=np.log(np.sort(np.maximum(c,.1))/100);L.append(dict(lnv=v,vm=np.r_[w.mean(),w.std(),rg,v,x],vl=w,size=np.r_[v,x[0]-x[2],x[1]-x[2]],txt=M.words(ds,i,runs)))
    return {k:np.stack([np.asarray(a[k],float) for a in L]) for k in L[0]}
def meta(ids): return np.array([json.load(open(f"{I}pics/p/{i}/meta.json"))["cm"] for i in ids],float)
def sample(runs):
    J=json.load(open(I+"sample.json"));ids=[f"c{j}" for j in J if all(os.path.exists(f"weigh/cat/{r}/c{j}.npz") for r in runs)];ix=np.array([int(i[1:]) for i in ids]);z=answers("cat",ids,runs,meta(ids));P=np.load(I+"cat_arrays.npz");z["emb"]=np.nan_to_num(np.concatenate([nrm(P[k][ix].astype(np.float32)) for k in K],-1));l0=np.full(len(P["lnkg"]),np.nan)
    for k in range(5): q=np.load(f"{I}l0_{k}.npz");l0[q["idx"]]=q["p"]
    z["dm"]=(l0[ix]-z["lnv"])[:,None];assert np.isfinite(z["dm"]).all();return ids,z,P["lnkg"][ix]-z["lnv"],np.load(I+"groups.npz")["fold"][ix]
def krrg(z,y,ds,tr,te,bl,fold,L=(.01,.03,.1,.3,1,3,10,30)):
    """M.krr with inner folds that never split a product group: the inner folds are the outer folds of the training products (Addition 2)"""
    P=np.ones((len(ds),1));K=M.gram(z,tr,bl,ds);h=fold[tr];R=[]
    for l in L:
        q=np.zeros(len(tr))
        for j in np.unique(h): q[h==j]=M.fit(K,P,y,tr[h!=j],tr[h==j],l)
        R.append((np.abs(y[tr]-q).sum(),l,q))
    _,l,q=min(R,key=lambda r:r[0]);return M.fit(K,P,y,tr,te,l),q,l
def _one(a): f,n=a;z,y,ds,fo,c=G_;te,tr=np.flatnonzero(fo==f),np.flatnonzero(fo!=f);p,q,l=krrg(z,y,ds,tr,te,c[n][0],fo);return f,n,float(np.abs(y[tr]-q).mean()),p,l
def _lk(k): Z,Yf,ds,tr,te,c,fold,y=G_;p,q,_=krrg(Z,Yf,ds,tr,te,c[k][0],fold);return float(np.abs(y-q).mean()),k,p
def nest(z,y,ds,fo,c,tops):
    """outer folds; candidates ranked by the grouped inner error; every number of averaged candidates from one pass"""
    global G_;G_=(z,y,ds,fo,c);J=[(f,n) for f in sorted(set(fo)) for n in c]
    with M.multiprocessing.get_context("fork").Pool(int(os.environ.get("NP","4"))) as W: R=W.map(_one,J,chunksize=1)
    O={t:np.full(len(y),np.nan) for t in tops};pk=[]
    for f in sorted(set(fo)):
        r=sorted([x for x in R if x[0]==f],key=lambda x:x[2]);pk.append((int(f),[(x[1],round(x[2],3),x[4]) for x in r]))
        for t in tops: O[t][fo==f]=np.mean([x[3] for x in r[:t]],0)
    return O,pk,{n:np.concatenate([x[3] for x in sorted(R,key=lambda x:x[0]) if x[1]==n]) for n in c}
b=lambda s:[(k,sc,1) for k in s.split("+") for sc in (0,.5)];BL={"answer":"vm","answer+words":"vm+txt","DimMix":"dm+size","answer+DimMix":"vm+dm","answer+DimMix+words":"vm+dm+txt","answer+DimMix+image":"vm+dm+emb","answer+DimMix+image+words":"vm+dm+emb+txt","answer+image+words":"vm+emb+txt"};CAND={k:[b(v),0,"all"] for k,v in BL.items() if k not in("DimMix",)};NOV={"DimMix":[b("dm+size"),0,"all"],"DimMix+image":[b("dm+size+emb"),0,"all"]}
def rep(n,e,p=None): print(f"{n:46s} ALDE {e.mean():.3f}  APE {np.abs(np.exp(p)-1).mean() if p is not None else np.nan:.3f}  within a factor of 2: {(e<np.log(2)).mean():.3f}",flush=True)
if A[0]=="dev":
    runs=A[1].split(",");top=[int(t) for t in (A[2] if len(A)>2 else "1,3,5").split(",")];ids,z,y,fo=sample(runs);ds=np.array(["cat"]*len(ids));print(len(ids),"products, runs",runs);rep("median density of the box",np.abs(y-np.median(y)),np.median(y)-y)
    for k,r in enumerate(runs): rep("answer, run "+r,np.abs(z["vl"][:,k]-y),z["vl"][:,k]-y)
    rep("mean answer",np.abs(z["vm"][:,0]-y),z["vm"][:,0]-y);rep("DimMix (photo and size), out of fold",np.abs(z["dm"][:,0]-y),z["dm"][:,0]-y);e0=np.abs(z["dm"][:,0]-y)
    for nm,c in (("ours",CAND),("without answers",NOV)):
        if nm!="ours" and os.environ.get("NOV")=="0": continue
        O,pk,R=nest(z,y,ds,fo,c,[t for t in top if t<=len(c)])
        for t,q in O.items(): e=np.abs(q-y);rep(f"nested {nm}, best {t}",e,q-y);np.save(f"logs/i2m_err_{A[1].replace(',','+')}_{nm.split()[0]}_{t}.npy",e)
        [print("    picked",f,r[:5]) for f,r in pk]
        o=np.argsort(fo,kind="stable");[print("    %-30s ALDE %.3f"%(n,np.abs(a-y[o]).mean())) for n,a in R.items()]
if A[0]=="lock":
    assert not os.path.exists(LK+"LOCK.json");os.makedirs(LK,exist_ok=True);sp=json.load(open(A[1]));runs=sp["runs"];ids,z,y,fo=sample(runs);H=[i for i in sorted(json.load(open(I+"house_ids.json")).values())];h=answers("house",H,runs,meta(H));E=np.load(I+"emb_h.npz");e={str(a):k for k,a in enumerate(E["ids"])};ix=[e[i] for i in H];h["emb"]=np.concatenate([nrm(E[k][ix].astype(np.float32)) for k in K],-1);q=np.load(I+"l0_5.npz");e={str(a):k for k,a in enumerate(q["ids"])};h["dm"]=(q["p"][[e[i] for i in H]]-h["lnv"])[:,None];Z={k:np.concatenate([z[k],h[k]]) for k in h};n=len(ids);Y=np.r_[y,np.full(len(H),np.nan)];ds=np.array(["cat"]*len(Y));tr,te=np.arange(n),np.arange(n,len(Y));OUT={}
    for nm,c,t in (("ours",CAND,sp["top"]),("no_vlm",NOV,1)):
        G_=(Z,np.where(np.isnan(Y),0,Y),ds,tr,te,c,np.r_[fo,np.full(len(H),-1)],y)
        with M.multiprocessing.get_context("fork").Pool(int(os.environ.get("NP","4"))) as W: R=W.map(_lk,list(c),chunksize=1)
        R.sort(key=lambda r:r[0]);print(nm,[(k,round(float(a),3)) for a,k,_ in R]);OUT[nm]=np.mean([r[2] for r in R[:t]],0)+h["lnv"]
    OUT["answers"]=h["vm"][:,0]+h["lnv"];OUT["dimmix"]=h["dm"][:,0]+h["lnv"];assert all(np.isfinite(v).all() for v in OUT.values());np.savez(LK+"pred.npz",ids=np.array(H),**OUT);s=lambda p:hashlib.sha256(open(p,"rb").read()).hexdigest();json.dump(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),spec=sp,pred=s(LK+"pred.npz"),code={p:s(p) for p in ("l1_i2m.py","mass2.py",I+"l0_dimmix.py")},n_train=n,n_photos=len(H)),open(LK+"LOCK.json","w"),indent=1);print("LOCK",s(LK+"LOCK.json"))
if A[0]=="score":
    assert not os.path.exists(LK+"RESULT.json"),"already scored";L=json.load(open(LK+"LOCK.json"));s=lambda p:hashlib.sha256(open(p,"rb").read()).hexdigest();assert s(LK+"pred.npz")==L["pred"];T=json.load(open(A[1]));P=np.load(LK+"pred.npz");IDS={v:k for k,v in json.load(open(I+"house_ids.json")).items()};pub={a:float(w)*.45359237 for a,w in re.findall(r"test_set_images/(\S+\.jpg) probably weighs about ([\d.e-]+)",open(I+"predictions.txt").read())}
    H=[str(i) for i in P["ids"]];f=[IDS[i] for i in H];ob=np.array([re.sub(r"_\d+\.\w+$","",a) for a in f]);m=np.log([T[o] for o in ob]);k=np.array([a in pub for a in f]);Q={n:P[n] for n in ("ours","no_vlm","answers","dimmix")};Q["image2mass"]=np.array([np.log(pub[a]) if a in pub else np.nan for a in f]);uo=sorted(set(ob));R=dict(lock=s(LK+"LOCK.json"),time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),photos=int(k.sum()),objects=len(uo),single={},multi={},tests=[])
    met=lambda d:dict(alde=float(np.abs(d).mean()),ape=float(np.abs(np.exp(d)-1).mean()),mnre=float(np.exp(-np.abs(d)).mean()),q=float((np.abs(d)<=np.log(2)).mean()));mm=np.array([m[ob==o][0] for o in uo]);U={}
    for n,p in Q.items(): R["single"][n]=met((p-m)[k]);U[n]=np.array([p[k&(ob==o)].mean() for o in uo]);R["multi"][n]=met(U[n]-mm)
    rg=np.random.default_rng(20261225);D=200000
    for nm,d,rf in (("single",np.array([(np.abs(Q["ours"]-m)-np.abs(Q["image2mass"]-m))[k&(ob==o)].mean() for o in uo]),.465),("multi",np.abs(U["ours"]-mm)-np.abs(U["image2mass"]-mm),.437)):
        t=sum(int((np.abs((rg.integers(0,2,(5000,len(d)))*2-1)@d)>=abs(d.sum())*(1-1e-9)).sum()) for _ in range(D//5000));R["tests"].append(dict(test=nm,ours=R[nm]["ours"]["alde"],image2mass=R[nm]["image2mass"]["alde"],published=rf,diff=float(d.mean()),ci=np.quantile(d[rg.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975]).tolist(),better=int((d<0).sum()),p=(t+1)/(D+1)))
    c=0
    for j,x in enumerate(sorted(R["tests"],key=lambda x:x["p"])): c=max(c,min(1,x["p"]*(2-j)));x["p_holm"]=c;x["win"]=bool(x["ours"]<x["published"] and x["diff"]<0 and c<.05)
    json.dump(R,open(LK+"RESULT.json","w"),indent=1);np.savez(LK+"scores.npz",ids=np.array(H),obj=ob,ln_mass=m,has_pub=k,**Q);print(json.dumps(R,indent=1))
