"""uiu: final step of the XDen-1K protocol, in three stages that must run in this order.
 python lock_score.py lock spec.json    predictions of folds 3-4 -> locked/<name>/<id>.npz and locked/LOCK.json (SHA-256 of every field, of the spec and of this script)
 python lock_score.py ref <s> <n>       references of folds 3-4 with PRISM's own registration code, in the separate folder confroot/ (only possible after LOCK.json exists)
 python lock_score.py score             scores every locked source once with PRISM's metric code -> locked/scores.npz, locked/RESULT.json (refuses to run a second time)
spec.json: {"E": [["tree:e2", 1], ["net:pe", 1]], "S": [...]}: weighted geometric mean of unit-mass fields, weights fixed from development results.
A track may also be {"mix": [...], "com": ["ikr_final.npz", weight], "inertia": ["ikr_final_I.npz", weight]}: the mixture is then moved by the moment projection of tiltlib.py towards kernel predictions of folds 3-4.
Sources: tree:<erun name>, net:<name> (recv/final_<name>.npz), vomp:, prism:tree, prism:neural."""
import sys,os,glob,json,hashlib,time,numpy as np
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S);from prism.preprocessing.voxelize import load_grid;from scipy import ndimage
FO=json.load(open(S+"/configs/splits/object_folds.json"))["folds"]["xden"];CF=sorted((i for i in FO if FO[i]>2),key=int);R="root/processed/xden/";CR="confroot/processed/xden/";LK="locked/LOCK.json";TARGET=dict(com_pct=2.25,inertia_log=.0717,l1=.292,density_mae=.572);REP=dict(uniform=(2.88,.111,.377,.675),PRISM_tree=(2.290,.0740,.296),PRISM_neural=(2.322,.0729,.305),PRISM_hybrid=(2.25,.0717,.292,.572))
sha=lambda p:hashlib.sha256(open(p,"rb").read()).hexdigest();assert len(CF)==336;N={}
def unit(q): q=np.maximum(np.asarray(q,np.float64),0);assert np.isfinite(q).all() and q.sum()>0;return q/q.sum()
def read(s,i,w):
    k,n=s.split(":",1)
    if k=="uniform": return np.ones(len(w))
    if k=="tree": return np.load(f"erun/{n}/{i}.npz")["q"]
    if k=="vomp": return 10.**np.load(f"f40/{i}.npz")["vomp"][:,0].astype(np.float64)
    if k=="prism": z=np.load(f"prism_run/pred_{n}/{i}.npz");f=np.zeros(64**3);f[z["w"]]=z["q"];return f[w]
    if n not in N: z=np.load(f"recv/final_{n}.npz");N[n]=({str(a):b for b,a in enumerate(z["ids"])},z["off"],z["p"])
    d,o,p=N[n];return p[o[d[i]]:o[d[i]+1]]
from tiltlib import project
def tz(f,i):
    if f not in N: z=np.load(f);N[f]=({str(a):b for b,a in enumerate(z["ids"])},z["p"])
    return N[f][1][N[f][0][i]]
def make(L,i,w):
    if isinstance(L,list): return mix(L,i,w)
    g=load_grid(f"{R}{i}/grid.npz");c,I=L.get("com"),L.get("inertia");return unit(project(w,mix(L["mix"],i,w),float(g["pitch"])/float(np.linalg.norm(g["extents"]))*100,tz(c[0],i) if c else None,c[1] if c else 0.,tz(I[0],i) if I else None,I[1] if I else 0.))
def mix(L,i,w): ws=np.array([float(b) for _,b in L]);return unit(np.exp(sum(a*np.log(np.maximum(unit(read(s,i,w)),1e-12)) for (s,_),a in zip(L,ws/ws.sum()))))
if sys.argv[1]=="lock":
    assert not os.path.exists(LK),"already locked";assert not glob.glob(CR+"*/reference.npz") and not any(os.path.exists(f"{R}{i}/reference.npz") for i in CF),"a confirmation reference exists"
    sp=json.load(open(sys.argv[2]));J={k:sp[k] for k in ("E","S") if k in sp};J.update(uniform=[["uniform:",1]],VoMP=[["vomp:",1]],PRISM_tree=[["prism:tree",1]],PRISM_neural=[["prism:neural",1]],PRISM_hybrid=[["prism:tree",1],["prism:neural",1]]);J.update({f"{k}_{t}":v for k in ("E","S") for t,v in sp.get("members_"+k,{}).items()});H={}
    for k,L in J.items():
        os.makedirs(f"locked/{k}",exist_ok=True)
        for i in CF: w=np.flatnonzero(ndimage.binary_fill_holes(load_grid(f"{R}{i}/grid.npz")["solid"]));p=f"locked/{k}/{i}.npz";np.savez_compressed(p,w=w.astype(np.int32),q=make(L,i,w).astype(np.float32));H[p]=sha(p)
        print("locked",k,L,flush=True)
    json.dump(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),spec=J,rules={"tests":"paired two-sided sign flip, 200,000 draws, Holm over com_pct and inertia_log of the tracks present, against the PRISM rerun","target":TARGET},code={p:sha(p) for p in ["lock_score.py","tiltlib.py",sys.argv[2]]+sorted({x[0] for L in J.values() if isinstance(L,dict) for x in (L.get("com"),L.get("inertia")) if x})},files=H),open(LK,"w"),indent=0);print("LOCK",sha(LK))
elif sys.argv[1]=="ref":
    assert os.path.exists(LK),"lock first";a,b=map(int,sys.argv[2:4])
    for i in CF[a::b]:
        os.makedirs(CR+i,exist_ok=True)
        for f in os.listdir(R+i):
            if not os.path.lexists(f"{CR}{i}/{f}"): os.symlink(os.path.abspath(f"{R}{i}/{f}"),f"{CR}{i}/{f}")
    if not os.path.lexists("confroot/raw"): os.symlink(os.path.abspath("root/raw"),"confroot/raw")
    import subprocess;e=dict(os.environ,PRISM_DATA=os.path.abspath("confroot"));L=CF[a::b]
    for k in range(0,len(L),12): subprocess.run([sys.executable,S+"/scripts/prepare_data.py","--dataset","xden","--stages","reference","--ids",*L[k:k+12]],env=e)
    print("REF_DONE",a,sum(os.path.exists(f"{CR}{i}/reference.npz") for i in L),len(L))
else:
    from prism.evaluation.metrics import build_reference,field_metrics
    assert not os.path.exists("locked/RESULT.json"),"already scored";K=json.load(open(LK));bad=[p for p,h in K["files"].items() if sha(p)!=h];assert not bad,bad[:3];src=list(K["spec"]);miss=[i for i in CF if not os.path.exists(f"{CR}{i}/reference.npz")];assert not miss,miss;T={k:[] for k in src};off=[]
    for i in CF:
        g=load_grid(f"{R}{i}/grid.npz")
        with np.load(f"{CR}{i}/reference.npz") as z:r=build_reference(g,{k:z[k] for k in z.files})
        off.append(r["offset_pct"])
        for k in src: z=np.load(f"locked/{k}/{i}.npz");f=np.zeros(64**3);f[z["w"]]=z["q"];T[k].append(field_metrics(f.reshape(64,64,64),r))
    off=np.array(off);T={k:{m:np.array([x[m] for x in v]) for m in v[0]} for k,v in T.items()};rg=np.random.default_rng(20261225);SG=rg.integers(0,2,(200000,336),dtype=np.int8)*2-1;BI=rg.integers(0,336,(10000,336))
    def flip(d): t=np.concatenate([np.abs(SG[a:a+20000].astype(np.float32)@d.astype(np.float32)) for a in range(0,len(SG),20000)]);return float(((t>=abs(d.sum())*(1-1e-6)).sum()+1)/(len(SG)+1))
    P=[];
    for t in ("E","S"):
        if t in T:
            for m in ("com_pct","inertia_log"): d=T[t][m]-T["PRISM_hybrid"][m];P.append(dict(track=t,metric=m,ours=float(T[t][m].mean()),rerun=float(T["PRISM_hybrid"][m].mean()),reported=TARGET[m],diff=float(d.mean()),ci=np.quantile(d[BI].mean(1),[.025,.975]).tolist(),better=int((d<0).sum()),p=flip(d)))
    c=0
    for k,x in enumerate(sorted(P,key=lambda x:x["p"])): c=max(c,min(1,x["p"]*(len(P)-k)));x["p_holm"]=c;x["win"]=bool(x["ours"]<x["reported"] and x["diff"]<0 and c<.05)
    g=lambda k,m,s=slice(None):float(T[k][m][s].mean());out=dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),lock=sha(LK),n=336,tests=P,means={k:{m:g(k,m) for m in T[k]} for k in src},com_by_offset={k:{"over5":g(k,"com_pct",off>5),"2to5":g(k,"com_pct",(off<=5)&(off>=2)),"under2":g(k,"com_pct",off<2)} for k in src},n_by_offset=[int((off>5).sum()),int(((off<=5)&(off>=2)).sum()),int((off<2).sum())],reported_by_PRISM=REP)
    np.savez("locked/scores.npz",ids=np.array(CF),off=off,**{f"{k}|{m}":v for k in src for m,v in T[k].items()});json.dump(out,open("locked/RESULT.json","w"),indent=1)
    for k in src: print(f"{k:16s} com %.3f inertia %.4f l1 %.4f dmae %.3f"%tuple(g(k,m) for m in ("com_pct","inertia_log","l1","density_mae")))
    for x in P: print(json.dumps(x))
