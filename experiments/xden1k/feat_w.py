"""H200: PRISM's global image embedding (mean over the ten renders; SigLIP + DINOv2-L as in the XDen-1K rerun) for the weighed sets.  python feat_w.py <PRISM source> <set> ... -> emb_w/<set>.npz"""
import os,sys,glob,numpy as np,torch;from PIL import Image
sys.path.insert(0,sys.argv[1]);torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".25")));import transformers;from transformers import AutoProcessor as _P,AutoImageProcessor as _I;_P.from_pretrained=_I.from_pretrained   # as in prism_feat.py: only the image half of the processor is used
from prism.preprocessing.encoders import ImageEncoders
snap=lambda r:glob.glob("hf/hub/models--"+r.replace("/","--")+"/snapshots/*")[0];enc=ImageEncoders(snap("google/siglip-so400m-patch14-384"),snap("facebook/dinov2-large"),device="cuda",dino_size=448);os.makedirs("emb_w",exist_ok=True)
for s in sys.argv[2:]:
    V=f"/dev/shm/pc3d_xden/views_{s}";ids=sorted(os.listdir(V));E=[enc.global_embedding([Image.open(f"{V}/{i}/views/v{k:02d}.jpg").convert("RGB") for k in range(10)]) for i in ids];np.savez(f"emb_w/{s}.npz",ids=np.array(ids),render=np.stack(E));print("EMB",s,len(ids),np.stack(E).shape,flush=True)
