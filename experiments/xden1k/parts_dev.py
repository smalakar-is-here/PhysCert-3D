"""uiu: part labels on the 64^3 grid for DEVELOPMENT objects (folds 0-2), training targets only, never inputs.
lab uint8: 0 no matter in the reconstruction, 1+k part k; dens g/cm^3 per part. Uses PRISM's registration (L, t) and part table."""
import sys,json,os,glob,numpy as np
from scipy import ndimage
from multiprocessing import Pool
R=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,R)
from prism.data.nifti import load_nifti
F=json.load(open(R+"/configs/splits/object_folds.json"))["folds"]["xden"];T="root/processed/xden/"
def one(i):
    assert F[i]<3
    o=f"parts/{i}.npz"
    if os.path.exists(o): return 1
    with np.load(T+i+"/reference.npz") as z:L,t=z["L"],z["t"]
    with np.load(T+i+"/grid.npz") as z:s=ndimage.binary_fill_holes(z["solid"]);org,p=z["origin"],float(z["pitch"])
    lac=np.asarray(load_nifti(f"data/dataset/{i}/optimized_lac.nii.gz")[0],np.float32);w=np.flatnonzero(s);x=org+(np.stack(np.unravel_index(w,(64,)*3),1)+.5)*p
    v=ndimage.map_coordinates(lac,((x-t)@np.linalg.inv(L).T).T,order=0,mode="constant",cval=0.)
    u=np.unique(v[v>0]);P=[q for q in json.load(open(f"data/dataset/{i}/part_lac_density.json")).values() if q.get("LAC")];la=np.array([q["LAC"] for q in P]);de=np.array([q["Density"] for q in P]);D=[];lab=np.zeros(64**3,np.uint8)
    u=u[:250]
    for k,a in enumerate(u):
        j=abs(la-a).argmin() if len(la) else -1;D.append(de[j] if j>=0 and abs(la[j]-a)<1e-3*max(la[j],1e-3) else a/.17);lab[w[v==a]]=k+1
    np.savez_compressed(o+".t.npz",lab=lab.reshape(64,64,64),dens=np.array(D,np.float32));os.replace(o+".t.npz",o);return 1
if __name__=="__main__":
    os.makedirs("parts",exist_ok=True)
    with Pool(4) as p:print("PARTS_DONE",sum(p.imap_unordered(one,[i for i in F if F[i]<3 and os.path.exists(T+i+"/reference.npz")])),flush=True)
