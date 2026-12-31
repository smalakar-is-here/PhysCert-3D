"""Track S: cells of the solid cut out by all mesh surfaces (PRISM's 'surf' grid, nothing else). cell_features(solid, surf, pitch) -> (n_solid_voxels, 13) float32
Interior voxels that no surface passes through are split into 6-connected cells; surface voxels join the nearest cell."""
import numpy as np
from scipy import ndimage
CR=ndimage.generate_binary_structure(3,3)
def cell_features(S,sf,pitch,ids=False):
    Z=S.shape[0];w=np.flatnonzero(S);dep=ndimage.distance_transform_edt(S);ds=ndimage.distance_transform_edt(~sf);free=S&~sf;L,n=ndimage.label(free);sz=np.bincount(L.ravel(),minlength=n+1);small=(sz<8);small[0]=False
    if small.any(): L[small[L]]=0
    if (L>0).any(): _,ix=ndimage.distance_transform_edt(L==0,return_indices=True);A=L[tuple(ix)]
    else: A=np.ones_like(L)
    a=A.ravel()[w];u,a=np.unique(a,return_inverse=True);k=len(u);N=np.bincount(a,minlength=k).astype(float);x=np.stack(np.unravel_index(w,(Z,)*3),1)+.5;c=np.stack([np.bincount(a,x[:,j],k)/N for j in range(3)],1);C=x.mean(0);rg=np.sqrt(((x-C)**2).sum(1).mean());d=dep.ravel()[w];md=np.bincount(a,d,k)/N;mx=np.zeros(k);np.maximum.at(mx,a,d)
    if ids: return a.astype(np.int32)                             # cell number of every solid voxel
    ext=(S&ndimage.binary_dilation(~S,CR)).ravel()[w].astype(float);ex=np.bincount(a,ext,k)/N;fr=N/N.sum();mn=np.full(k,1e9);np.minimum.at(mn,a,d)
    return np.c_[sf.ravel()[w],ds.ravel()[w]/10,ds.ravel()[w]/np.maximum(d,1),fr[a],np.log(N*pitch**3)[a]/5,(md/d.max())[a],ex[a],(mn[a]>1.8),((c-C)/rg)[a],np.full(len(w),np.log((fr>.01).sum())),(fr[a]*np.log(fr[a]+1e-9))].astype(np.float32)
if __name__=="__main__":
    import sys,json,glob,os
    sys.path.insert(0,glob.glob("prism_ref/PRISM-*")[0]);from prism.preprocessing.voxelize import load_grid
    a,b=map(int,sys.argv[1:3]);R="root/processed/xden/";D=sys.argv[3] if len(sys.argv)>3 else "cs";os.makedirs(D,exist_ok=True)
    for i in sorted(os.listdir(R),key=int)[a::b]:
        g=load_grid(f"{R}{i}/grid.npz");S=ndimage.binary_fill_holes(g["solid"]);np.save(f"{D}/{i}.npy",cell_features(S,g["surf"].astype(bool),float(g["pitch"]),D=="cid"))
    print("CELLS_DONE",a)
