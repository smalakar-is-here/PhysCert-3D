"""uiu: voxel features from the vision-language answers (amendment X5).  python ask_feat.py <in dir> <out dir>
For every solid voxel: region of its nearest exterior voxel -> centred and raw log density, a distance-weighted version, hollowness, log mean density, 16 region components (raw and centred), 16 object components.
Medians and PCA bases come from development objects only. Answers without hidden states (larger model, X9) give the first five columns only (5: log mean density missing, so 4 of them carry information)."""
import sys,os,glob,json,numpy as np;from scipy import ndimage
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S);from prism.preprocessing.voxelize import load_grid
A,O=sys.argv[1:3];os.makedirs(O,exist_ok=True);FO=json.load(open(S+"/configs/splits/object_folds.json"))["folds"]["xden"];ids=[i for i in sorted(FO,key=int) if os.path.exists(f"{A}/{i}.npz")];Q={}
for i in ids:
    with np.load(f"{A}/{i}.npz") as z: Q[i]={k:z[k] for k in z.files}
dev=[i for i in ids if FO[i]<3];med=np.nanmedian(np.concatenate([Q[i]["d"] for i in dev]));gm=np.nan_to_num(np.nanmedian(np.stack([Q[i]["g"] for i in dev]),0),nan=1.);HS=all("h" in Q[i] for i in ids)
def pca(X,k): m=X.mean(0);_,s,v=np.linalg.svd(X-m,full_matrices=False);return m,(v[:k]/(s[:k,None]/np.sqrt(len(X)))).T
f32=lambda i,k:Q[i][k].astype(np.float32)
if HS: PR=pca(np.concatenate([f32(i,"h")[:,0] for i in dev]),16);PC=pca(np.concatenate([f32(i,"h")[:,0]-f32(i,"h")[:,0].mean(0) for i in dev]),16);PG=pca(np.stack([f32(i,"hg")[2] for i in dev]),16)
bad=0
for i in ids:
    q=Q[i];sl=ndimage.binary_fill_holes(load_grid(f"root/processed/xden/{i}/grid.npz")["solid"]);w=np.flatnonzero(sl);e=q["e"];a=q["a"].astype(int);R=len(q["d"]);d=q["d"].copy();bad+=np.isnan(d).any();d=np.where(np.isnan(d),np.nanmean(d) if np.isfinite(d).any() else med,d);ld=np.log(d.clip(.02,12))
    m=np.ones(64**3,bool);m[e]=False;_,ix=ndimage.distance_transform_edt(m.reshape((64,)*3),return_indices=True);row=np.zeros(64**3,int);row[e]=np.arange(len(e));r=a[row[np.ravel_multi_index(ix,(64,)*3).ravel()[w]]]
    D=np.stack([ndimage.distance_transform_edt((lambda t:(t.__setitem__(e[a==k],False),t)[1])(np.ones(64**3,bool)).reshape((64,)*3)).ravel()[w] for k in range(R)],1);W=np.exp(-(D-D.min(1,keepdims=True))/4);W/=W.sum(1,keepdims=True);sm=W@ld
    h=q["h"][:,0].astype(np.float32) if HS else None;g=np.where(np.isnan(q["g"]),gm,q["g"]);x=np.c_[ld[r]-ld[r].mean(),ld[r],sm-sm.mean(),np.full(len(w),g[0]),np.full(len(w),np.log(max(g[1],.02)))]
    if HS: x=np.c_[x,((h-PR[0])@PR[1])[r],((h-h.mean(0)-PC[0])@PC[1])[r],np.repeat(((q["hg"][2].astype(np.float32)-PG[0])@PG[1])[None],len(w),0)]
    np.save(f"{O}/{i}.npy",x.astype(np.float32))
print("ASKFEAT",len(ids),"objects with a missing region answer",bad,x.shape)
