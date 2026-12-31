"""H200: development inputs and labels for the TPU runner (arrays of train41's cache) -> /dev/shm/pc3d_xden/up/dev.npz; conf=1 -> conf.npz (inputs only, no label exists here)"""
import sys,json,os,numpy as np,torch
R="/dev/shm/pc3d_xden/";os.makedirs(R+"up",exist_ok=True);n="conf" if len(sys.argv)>1 else "dev";c=torch.load(R+n+"41.pt",weights_only=False);FO=json.load(open("object_folds.json"))["folds"]["xden"]
A={k:v.numpy() for k,v in c["A"].items()};assert n=="dev" or not ({"y","com","I","lab"}&set(A));np.savez(R+f"up/{n}.npz",ids=np.array(c["ids"]),fold=np.array([FO[i] for i in c["ids"]]),n=np.array(c["n"]),m=np.array(c["m"]),**A);print({k:(v.shape,str(v.dtype)) for k,v in A.items()},max(c["n"]),os.path.getsize(R+f"up/{n}.npz")/1e9)
