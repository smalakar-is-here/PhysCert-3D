"""H200: image features of the PRISM rerun (track S, all mesh surfaces, PRISM's ten views), with DINOv2-L in place of the gated DINOv3-L (X1).
Same steps as PRISM's stages 'features' and 'pca', but the lifted features are not stored: pass 1 keeps the PCA samples of the development objects
(same generator, same object order as AppearancePCA.fit), pass 2 writes <out>/<id>/{appearance_pca128.npz,embedding.npz}.
 python prism_feat.py <prism source> <views dir> <out dir>"""
import os,sys,glob,time,json
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
SRC,V,O=sys.argv[1:4];sys.path.insert(0,SRC)
import torch,yaml;torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".3")))
import transformers;from transformers import AutoProcessor as _P,AutoImageProcessor as _I;_P.from_pretrained=_I.from_pretrained          # only the image half of SigLIP's processor is used; its tokenizer needs a missing package
from prism.preprocessing.encoders import ImageEncoders,photo_embedding
from prism.preprocessing.lifting import lift_features
from prism.preprocessing.appearance_pca import AppearancePCA
from prism.preprocessing.voxelize import load_grid
from prism.data.splits import Splits
snap=lambda r:glob.glob("hf/hub/models--"+r.replace("/","--")+"/snapshots/*")[0]
enc=ImageEncoders(snap("google/siglip-so400m-patch14-384"),snap("facebook/dinov2-large"),device="cuda",dino_size=448)
_t=enc.dino_patch_tokens;mem={}
def tok(im):                                                      # one encoder pass for embedding and lifting
    k=tuple(map(id,im))
    if k not in mem: mem.clear();mem[k]=(_t(im),im)
    return mem[k][0]
enc.dino_patch_tokens=tok
cfg=yaml.safe_load(open(SRC+"/configs/final_pipeline.yaml"));A=cfg["appearance"];sp=Splits(SRC+"/configs/splits/object_folds.json");dev=sp.development("xden");ids=dev+sp.confirmation("xden")
ims=lambda i:[Image.open(f"{V}/{i}/views/v{k:02d}.jpg").convert("RGB") for k in range(10)]
LC="/dev/shm/pc3d_xden/lift/";os.makedirs(LC,exist_ok=True)
def lift(i,im,keep=False):                                       # pass 1 keeps the lifted features and the mean patch token in memory-backed storage; pass 2 reads and deletes them
    p=LC+i+".npz"
    if os.path.exists(p):
        with np.load(p) as z:return {k:z[k] for k in z.files}
    l=lift_features(load_grid(f"obj/{i}/grid.npz"),im,enc,cfg["views"])
    if keep: np.savez(LC+"t.npz",**l);np.save(LC+i+".tok.npy",tok(im).mean(1,keepdim=True).cpu().numpy());os.replace(LC+"t.npz",p)
    return l
os.makedirs(O,exist_ok=True);P=O+"/appearance_pca128.npz";t=time.time()
if os.path.exists(P): pca=AppearancePCA.load(P)
else:
    pca=AppearancePCA(int(A["pca_components"]),int(A["pca_samples_per_object"]),int(A["pca_seed"]));rng=np.random.default_rng(pca.seed);S=[]
    for n,i in enumerate(dev):
        l=lift(i,ims(i),True);f=l["feat"][l["nvis"]>0];S.append(f[rng.choice(len(f),min(pca.samples_per_object,len(f)),replace=False)].astype(np.float32))
        if n%50==0: print("pca",n,len(dev),round(time.time()-t),"s",flush=True)
    m=PCA(pca.n_components,random_state=pca.seed).fit(np.concatenate(S));pca.mean,pca.components,pca.scale=m.mean_.astype(np.float32),m.components_.astype(np.float32),float(np.sqrt(m.explained_variance_[0]));pca.save(P);print("PCA explained",m.explained_variance_ratio_.sum().round(3),flush=True)
for n,i in enumerate(ids):
    d=f"{O}/{i}"
    if os.path.exists(d+"/embedding.npz"): continue
    os.makedirs(d,exist_ok=True);im=ims(i);np.savez(d+"/appearance_pca128.npz",**pca.transform(lift(i,im)));T=LC+i+".tok.npy";os.path.exists(T) and (mem.clear(),mem.__setitem__(tuple(map(id,im)),(torch.from_numpy(np.load(T)).cuda(),im)));e={"render":enc.global_embedding(im)}
    if os.path.exists(f"photo/{i}.jpg"): e["photo"]=photo_embedding(enc,Image.open(f"photo/{i}.jpg"))
    np.savez(d+"/embedding.npz",**e);[os.remove(x) for x in glob.glob(LC+i+".*")]
    if n%50==0: print("feat",n,len(ids),round(time.time()-t),"s",flush=True)
print("PRISM_FEAT_DONE",len(glob.glob(O+"/*/embedding.npz")),round(time.time()-t),"s",flush=True)
