"""uiu: PRISM's 316 voxel features of every object, half precision -> root/processed/xden/<id>/x316.npy   python prism_x316.py <shard> <n>"""
import sys,os,glob,time,numpy as np
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S)
from prism.config import load_config
from prism.data.splits import Splits
from prism.data.store import ObjectStore
from prism.pipeline import union_groups,stack_groups
from prism.density.voxel_features import group_features
from prism.models.neural_field import to_half
a,b=map(int,sys.argv[1:3]);cfg=load_config();g=union_groups(cfg);sp=Splits(S+"/configs/splits/object_folds.json");st=ObjectStore("root","xden",128);t=time.time()
for n,i in enumerate((sp.development("xden")+sp.confirmation("xden"))[a::b]):
    p=f"root/processed/xden/{i}/x316.npy"
    if os.path.exists(p): continue
    o=st.get(i);np.save(p[:-4]+".t.npy",to_half(stack_groups(group_features(o.context(),g),g)));os.replace(p[:-4]+".t.npy",p);o.release()
    if n%50==0: print(n,round(time.time()-t),"s",flush=True)
print("X316_DONE",a,flush=True)
