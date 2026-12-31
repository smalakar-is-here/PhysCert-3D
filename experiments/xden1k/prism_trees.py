"""uiu: PRISM rerun, tree member, with PRISM's own functions and configuration.  python prism_trees.py <tag 0|1|2|9>
tag 0-2: trained on the other two development folds, predicts fold <tag>; tag 9: trained on all development objects, predicts folds 3-4 (no reference of them is read).
Also stores the 316 voxel features in half precision (used by the neural member on the H200)."""
import sys,os,glob,time,numpy as np
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S)
from prism.config import load_config
from prism.data.splits import Splits
from prism.data.store import ObjectStore
from prism.pipeline import train_field,FieldEnsemble,union_groups,stack_groups
from prism.density.voxel_features import group_features
tag=int(sys.argv[1]);t=time.time();cfg=load_config();tree=[m for m in cfg["field"]["members"] if m["type"]=="tree"];sp=Splits(S+"/configs/splits/object_folds.json");st=ObjectStore("root","xden",128)
dev=sp.development("xden");tr=[i for i in dev if sp.fold("xden",i)!=tag];te=[i for i in dev if sp.fold("xden",i)==tag] if tag<9 else sp.confirmation("xden");run=f"prism_run/{'fold%d'%tag if tag<9 else 'development'}";os.makedirs(run,exist_ok=True);log=lambda *a:print(round(time.time()-t),*a,flush=True)
train_field(cfg,[st.get(i) for i in tr],run,members=tree,init_tag=tag,log=log)
E=FieldEnsemble.load(run,cfg);out="prism_run/pred_tree";os.makedirs(out,exist_ok=True)
for n,i in enumerate(te):
    if os.path.exists(f"{out}/{i}.npz"): continue
    o=st.get(i);f=E.predict(o)["tree_field"].ravel();w=np.flatnonzero(f>0);np.savez_compressed(f"{out}/t{tag}_{i}.npz",w=w.astype(np.int32),q=f[w].astype(np.float32));os.replace(f"{out}/t{tag}_{i}.npz",f"{out}/{i}.npz");o.release()
    if n%50==0: log("predicted",n,len(te))
log("TREES_DONE",tag)
