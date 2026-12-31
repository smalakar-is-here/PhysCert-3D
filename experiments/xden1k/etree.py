"""uiu, track E: boosted trees on exterior-only voxel features (second member of our model).
 python etree.py feat <shard> <n>                 -> ef/<id>.npy (float16, all solid voxels)
 python etree.py fit <name> <tag 0|1|2|9> [key=value]  -> erun/<name>/<id>.npz (relative density of the held-out objects, mean of the seeds)
PRISM's geometry/context/multiscale groups are computed on the filled solid; its 28 descriptors are NOT used (they include hidden mesh area)."""
import sys,os,glob,json,time,numpy as np
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S)
from prism.density.voxel_features import VoxelContext,group_features,sample_voxels
from prism.preprocessing.voxelize import load_grid
from scipy import ndimage
FO=json.load(open(S+"/configs/splits/object_folds.json"))["folds"]["xden"];R="root/processed/xden/";t0=time.time();log=lambda *a:print(round(time.time()-t0),*a,flush=True);os.makedirs("ef",exist_ok=True)
SL={};  # column groups
def names(): k=0;o={};[o.__setitem__(n,(sum(x for _,x in L[:i]),sum(x for _,x in L[:i+1]))) for i,(n,_) in enumerate(L)];return o
L=[("geometry",10),("context",10),("multiscale",12),("desc",10),("mat",4),("lift",64),("dlift",64),("hid",32),("vol",32)]
if sys.argv[1]=="feat":
    a,b=map(int,sys.argv[2:4])
    for n,i in enumerate(sorted(FO,key=lambda i:(FO[i]>2,int(i)))[a::b]):
        if os.path.exists(f"ef/{i}.npy"): continue
        g=load_grid(f"{R}{i}/grid.npz")
        with np.load(f"f40/{i}.npz") as z:f={k:z[k] for k in z.files}
        sf=np.zeros(64**3,bool);sf[f["e"]]=True;c=VoxelContext({**g,"surf":sf.reshape(64,64,64)});w=f["w"];assert (c.w_all==w).all();G=group_features(c,["geometry","context","multiscale"],w)
        q=np.zeros(64**3,bool);q[f["e"][f["nvis"]>0]]=True;_,ix=ndimage.distance_transform_edt(~q.reshape(64,64,64),return_indices=True);row=np.zeros(64**3,int);row[f["e"]]=np.arange(len(f["e"]));lf=f["lift"].astype(np.float32);l=lf[row[np.ravel_multi_index(ix,(64,)*3).ravel()[w]]]
        p=float(g["pitch"]);e=np.sort(g["extents"])[::-1];d=c.depth.ravel()[w];vm=f["vomp"].astype(np.float32);ds=np.array([*np.log(e),np.log(len(w)*p**3),np.log(len(f["e"])*p**2),np.log(len(w)/np.prod((e/p).clip(1))),np.log(d.max()*p),np.log(d.mean()*p),np.log(e[2]/e[0]),np.log(e[1]/e[0])],np.float32)
        x=np.c_[G["geometry"],G["context"],G["multiscale"],np.repeat(ds[None],len(w),0),vm[:,0]-vm[:,0].mean(),vm[:,0]-3,(vm[:,1]-9)/2,(vm[:,2]-.35)*10,l,l-lf[f["nvis"]>0].mean(0),f["hid"],f["vol"]]
        np.save(f"ef/t{i}.npy",np.clip(x,-6e4,6e4).astype(np.float16));os.replace(f"ef/t{i}.npy",f"ef/{i}.npy")
        if n%50==0: log("feat",n,x.shape)
    log("FEAT_DONE",a)
else:
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    name,tag=sys.argv[2],int(sys.argv[3]);P=dict(vox=1000,it=400,lr=.06,leaf=24,l2=1.,mf=1.,seeds=3,no="",stack="",cs=0,d28=0,vl="");
    for a in sys.argv[4:]: k,v=a.split("=");P[k]=type(P[k])(v)
    N=names();cols=np.concatenate([np.arange(*N[n]) for n,_ in L if n not in P["no"].split(",")]);dev=sorted((i for i in FO if FO[i]<3),key=int);tr=[i for i in dev if FO[i]!=tag];te=[i for i in dev if FO[i]==tag] if tag<9 else sorted((i for i in FO if FO[i]>2),key=int);out=f"erun/{name}";os.makedirs(out,exist_ok=True);M=[]
    for s in range(P["seeds"]):
        X=[];Y=[];W=[]
        for i in tr:
            x=np.load(f"ef/{i}.npy",mmap_mode="r");w=np.flatnonzero(ndimage.binary_fill_holes(load_grid(f"{R}{i}/grid.npz")["solid"]));k=np.sort(np.random.default_rng([s,int(i)]).permutation(len(w))[:P["vox"]])
            with np.load(f"{R}{i}/reference.npz") as z:r=z["rho"].astype(np.float64).ravel()[w];iou=float(z["iou"])
            v=np.asarray(x[k][:,cols],np.float32);v=np.c_[v,np.load(f"cs/{i}.npy")[k]] if P["cs"] else v;v=np.concatenate([v]+[np.load(f"{q}/{i}.npy")[k] for q in P["vl"].split("+")],1) if P["vl"] else v;v=np.c_[v,np.repeat(np.load(f"{R}{i}/descriptors.npz")["values"][None],len(v),0)] if P["d28"] else v;X.append(v);Y.append(np.clip(r[k]/r.mean(),0,8));W.append(np.full(len(k),iou))
        m=H(max_iter=P["it"],learning_rate=P["lr"],max_leaf_nodes=P["leaf"],min_samples_leaf=40,l2_regularization=P["l2"],max_features=P["mf"],random_state=s).fit(np.concatenate(X),np.concatenate(Y),sample_weight=np.concatenate(W));M.append(m);log("trained seed",s)
    for i in te:
        x=np.load(f"ef/{i}.npy").astype(np.float32)[:,cols];x=np.c_[x,np.load(f"cs/{i}.npy")] if P["cs"] else x;x=np.concatenate([x]+[np.load(f"{q}/{i}.npy") for q in P["vl"].split("+")],1) if P["vl"] else x;x=np.c_[x,np.repeat(np.load(f"{R}{i}/descriptors.npz")["values"][None],len(x),0)] if P["d28"] else x;q=0
        for m in M: d=np.maximum(m.predict(x),.02);q=q+d/d.mean()/len(M)
        np.savez_compressed(f"{out}/{i}.npz",q=q.astype(np.float32))
    log("ETREE_DONE",name,tag)
