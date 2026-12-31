"""H200: track S version of dev.npz (adds PRISM's surface grid: flag and distance) without reloading every object -> /dev/shm/pc3d_xden/up/srf.npz (aligned with dev.npz)"""
import numpy as np
from scipy import ndimage
from cells import cell_features
R="/dev/shm/pc3d_xden/up/";z=np.load(R+"dev.npz");ids=z["ids"];n=z["n"];w=z["w"];o=np.r_[0,np.cumsum(n)];S=[]
for k,i in enumerate(ids):
    with np.load(f"obj/{i}/grid.npz") as g:s=g["surf"].astype(bool);p=float(g["pitch"]);S0=ndimage.binary_fill_holes(g["solid"])
    assert (np.flatnonzero(S0)==w[o[k]:o[k+1]]).all();S.append(cell_features(S0,s,p).astype(np.float16))
np.savez(R+"srf.npz",ids=ids,srf=np.concatenate(S));print("SRF",len(ids))
