"""uiu: scores of development out-of-fold predictions with PRISM's own metric code; single sources and geometric means.
 python eval_oof.py tree:e1 net:e1_plain prism:tree ... [gm=all|a+b,c+d]   (net:<name> reads recv/oof_<name>.npz)"""
import sys,glob,json,os,numpy as np
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S)
from prism.evaluation.metrics import build_reference,field_metrics
from prism.preprocessing.voxelize import load_grid
R="root/processed/xden/";FO=json.load(open(S+"/configs/splits/object_folds.json"))["folds"]["xden"];src=[a for a in sys.argv[1:] if ":" in a];gm=[a[3:] for a in sys.argv[1:] if a.startswith("gm=")];dev=sorted((i for i in FO if FO[i]<3),key=int);N={}
def rd(s,i,w):
    k,n=s.split(":",1)
    if k=="tree":
        with np.load(f"erun/{n}/{i}.npz") as z:return z["q"]
    if k=="vomp":
        with np.load(f"f40/{i}.npz") as z:return 10.**z["vomp"][:,0].astype(np.float64)
    if k=="prism":
        with np.load(f"prism_run/pred_{n}/{i}.npz") as z:
            f=np.zeros(64**3);f[z["w"]]=z["q"];return f[w]
    if n not in N: z=np.load(f"recv/oof_{n}.npz");N[n]=({str(a):b for b,a in enumerate(z["ids"])},z["off"],z["p"])
    d,o,p=N[n];j=d[i];return p[o[j]:o[j+1]].astype(np.float64)
gmean=lambda L:np.exp(np.mean([np.log(np.maximum(q/q.sum(),1e-12)) for q in L],0));mix=[tuple(src)] if gm==["all"] else [tuple(src[int(x)] for x in g.split("+")) for a in gm for g in a.split(",") if a!="all"]
os.makedirs("cache_ref",exist_ok=True);T={k:[] for k in ["uniform"]+src+mix};off=[]
for i in dev:
    g=load_grid(f"{R}{i}/grid.npz")
    with np.load(f"{R}{i}/reference.npz") as z:r=build_reference(g,{k:z[k] for k in z.files})
    w=np.flatnonzero(r["solid"]);off.append(r["offset_pct"]);Q={s:np.asarray(rd(s,i,w),np.float64) for s in src};Q["uniform"]=np.ones(len(w))
    for m in mix: Q[m]=gmean([Q[s] for s in m])
    for k,q in Q.items(): f=np.zeros(64**3);f[w]=q;m=field_metrics(f.reshape(64,64,64),r);T[k].append([m["com_pct"],m["inertia_log"],m["l1"],m["density_mae"]])
off=np.array(off);print("n",len(dev),"offset>5%:",(off>5).sum(),"<2%:",(off<2).sum());b=None
for k,v in T.items():
    v=np.array(v);T[k]=v;print(f"{' + '.join(k) if isinstance(k,tuple) else k:44s} com %.3f inertia %.4f l1 %.4f dmae %.3f"%tuple(v.mean(0)),"| com >5%%: %.2f 2-5%%: %.2f <2%%: %.2f"%(v[off>5,0].mean(),v[(off<=5)&(off>=2),0].mean(),v[off<2,0].mean()),"| folds",[round(v[[FO[i]==f for i in dev],0].mean(),3) for f in range(3)])
np.savez("last_eval.npz",ids=np.array(dev),off=off,**{(" + ".join(k) if isinstance(k,tuple) else k):v for k,v in T.items()})
