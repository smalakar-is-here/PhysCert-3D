"""H200: PhysXNet grids -> physx.npy (n,64^3 uint8 labels) + physx.json (densities, longest side in cm, category, usable flag)"""
import glob,json,sys,numpy as np,time,os
R="/dev/shm/pc3d_xden/";os.makedirs(R,exist_ok=True)   # home quota is full: labels live in memory-backed storage
F=sorted(glob.glob("physx/*.npz"));t=time.time();P=np.lib.format.open_memmap(R+"physx_t.npy","w+",np.uint8,(len(F),64**3));M=dict(id=[],dens=[],dim=[],cat=[],ok=[])
for i,f in enumerate(F):
    with np.load(f) as z:l=z["lab"].ravel();d=z["dens"];m=z["dim"];c=str(z["cat"])
    P[i]=l;n=int((l>0).sum());v=np.unique(d[np.unique(l[l>1]).astype(int)-2]) if (l>1).any() else [];e=(l==1).sum()/max(n,1)
    M["id"].append(os.path.basename(f)[:-4]);M["dens"].append([float(min(max(x,.01),25)) for x in d]);M["dim"].append(float(np.clip(m.max() if len(m) else 30,2,500)));M["cat"].append(c)
    M["ok"].append(0. if n<200 or not len(v) else 1. if len(v)>1 or e>.05 else .3)
    if i%4000==0: print(i,len(F),round(time.time()-t),"s",flush=True)
P.flush();os.replace(R+"physx_t.npy",R+"physx.npy");json.dump(M,open("physx.json","w"));print("PACKED",len(F),"usable",sum(x>0 for x in M["ok"]),"informative",sum(x==1 for x in M["ok"]),round(time.time()-t),"s",flush=True)
