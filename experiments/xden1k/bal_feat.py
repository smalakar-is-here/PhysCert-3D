"""uiu: voxel features from the balance answers (amendment X6).  python bal_feat.py <bal dir> <out dir>
Columns: relative height t, then four object-level signals s (log-odds/10, order disagreement/10, height answer/50, log density ratio) and their products with t, then 16 components of the hidden state (basis from development objects)."""
import sys,os,glob,json,numpy as np;from scipy import ndimage
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S);from prism.preprocessing.voxelize import load_grid
A,O=sys.argv[1:3];os.makedirs(O,exist_ok=True);FO=json.load(open(S+"/configs/splits/object_folds.json"))["folds"]["xden"];ids=[i for i in sorted(FO,key=int) if os.path.exists(f"{A}/{i}.npz")];Q={i:np.load(f"{A}/{i}.npz") for i in ids};dev=[i for i in ids if FO[i]<3];h={i:Q[i]["h"][:,0].astype(np.float32).mean(0) for i in ids}
X=np.stack([h[i] for i in dev]);m=X.mean(0);_,s,v=np.linalg.svd(X-m,full_matrices=False);P=(v[:16]/(s[:16,None]/np.sqrt(len(X)))).T;bad=0
for i in ids:
    q=Q[i];w=np.flatnonzero(ndimage.binary_fill_holes(load_grid(f"root/processed/xden/{i}/grid.npz")["solid"]));y=(w//64)%64+.5;t=(y-y.mean())/(np.ptp(y)+1)*2;a=q["a"];sg=np.array([q["lo"].mean()/10,abs(q["lo"][0]-q["lo"][1])/10,np.nan_to_num((a[2]-q["cv"])/50),np.nan_to_num(np.log(max(a[0],.02)/max(a[1],.02)))]);bad+=np.isnan(a).any()
    np.save(f"{O}/{i}.npy",np.c_[t,np.repeat(sg[None],len(w),0),t[:,None]*sg,np.repeat(((h[i]-m)@P)[None],len(w),0)].astype(np.float32))
print("BALFEAT",len(ids),"incomplete answers",bad)
