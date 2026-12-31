"""H200: PRISM rerun, neural member, with PRISM's NeuralField class, configuration, seeds and object order.  python prism_neural.py <tag> ...
Reads features and references of development objects; for tag 9 it predicts folds 3-4 from features only."""
import ctypes,sys,os,time,json;_l=ctypes.CDLL("libcuda.so.1");_l.cuInit(0);_l.cuDevicePrimaryCtxSetFlags_v2(0,4)
S,X=sys.argv[1:3];sys.path.insert(0,S);import numpy as np,torch;torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".2")))
from prism.config import load_config
from prism.data.splits import Splits
from prism.pipeline import build_member,checkpoint_path,relative_density_target
from prism.evaluation.metrics import build_reference
from prism.preprocessing.voxelize import load_grid
from prism.models.neural_field import NeuralField
from scipy import ndimage
t=time.time();log=lambda *a:print(round(time.time()-t),*a,flush=True);cfg=load_config();m=[m for m in cfg["field"]["members"] if m["type"]=="neural"][0];sp=Splits(S+"/configs/splits/object_folds.json");dev=sp.development("xden");I={}
def item(i):
    if i not in I:
        g=load_grid(f"obj/{i}/grid.npz")
        with np.load(f"ref/{i}.npz") as z:r=build_reference(g,{k:z[k] for k in z.files})
        w=np.flatnonzero(r["solid"]);I[i]=dict(X=np.load(f"{X}/{i}/x316.npy",mmap_mode="c"),xyz=((np.array(np.unravel_index(w,(64,)*3)).T+.5)*r["pitch"]).astype(np.float32),y=relative_density_target(r,w,8.).astype(np.float32),com=r["com"],inertia=r["inertia"],diagonal=r["diagonal"],iou=r["iou"])
    return I[i]
os.makedirs("prism_run/pred_neural",exist_ok=True)
for tag in map(int,sys.argv[3:]):
    tr=[i for i in dev if sp.fold("xden",i)!=tag];te=[i for i in dev if sp.fold("xden",i)==tag] if tag<9 else sp.confirmation("xden");run=f"prism_run/{'fold%d'%tag if tag<9 else 'development'}";M=[]
    for s in cfg["seeds"]:
        p=checkpoint_path(run,m,s)
        if not p.exists(): n=build_member(cfg,m,s,"cuda");n.fit([item(i) for i in tr],init_seed=100*s+tag,log=log);n.save(p);log("trained",tag,s)
        M.append(NeuralField.load(p,device="cuda"))
    for i in te:
        w=np.flatnonzero(ndimage.binary_fill_holes(load_grid(f"obj/{i}/grid.npz")["solid"]));x=np.load(f"{X}/{i}/x316.npy");q=0
        for n in M: d=n.predict_relative(x).astype(np.float64);q=q+d/d.sum()/len(M)
        np.savez_compressed(f"prism_run/pred_neural/{i}.npz",w=w.astype(np.int32),q=q.astype(np.float32))
    log("NEURAL_DONE",tag)
