"""uiu: splits exported network features (recv/ex_<tag>_<dev|conf>.npz: log density + 32 components per solid voxel) into <tag>/<id>.npy and writes the zero-shot field to erun/<tag>/<id>.npz.  python ex_split.py <tag> <dev|conf>"""
import sys,os,numpy as np
t,p=sys.argv[1:3];z=np.load(f"recv/ex_{t}_{p}.npz");o,F=z["off"],z["F"];os.makedirs(t,exist_ok=True);os.makedirs(f"erun/{t}",exist_ok=True)
for k,i in enumerate(z["ids"]):
    f=F[o[k]:o[k+1]].astype(np.float32);assert len(f)==len(np.load(f"f40/{i}.npz")["w"]),i;np.save(f"{t}/{i}.npy",np.c_[f[:,0]-f[:,0].mean(),f]);np.savez_compressed(f"erun/{t}/{i}.npz",q=np.exp(f[:,0]))
print("SPLIT",t,p,len(z["ids"]),F.shape)
