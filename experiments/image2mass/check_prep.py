"""uiu: do photos prepared by prep_i2m.py give the embeddings of the catalog archive?  (40 catalog photos, DINOv2 and CLIP; no weight is read)"""
import json,numpy as np,torch;from PIL import Image;from transformers import AutoModel,AutoImageProcessor
torch.set_num_threads(3);J=json.load(open("sample.json"));J=[J[k] for k in np.random.default_rng(0).permutation(len(J))[:40]];P=np.load("cat_arrays.npz");c=lambda a,b:(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
for k,n in dict(dino="facebook/dinov2-base",clip="openai/clip-vit-large-patch14").items():
    p=AutoImageProcessor.from_pretrained(n);N=AutoModel.from_pretrained(n).eval();o=[]
    with torch.inference_mode():
        for i in J: x=p(images=[Image.open(f"pics/p/c{i}/v0.jpg").convert("RGB").resize((256,256),Image.LANCZOS)],return_tensors="pt")["pixel_values"];y=N(pixel_values=x).pooler_output if k=="dino" else N.get_image_features(pixel_values=x);y=y if torch.is_tensor(y) else y.pooler_output;o.append(y[0].numpy())
    q=c(np.stack(o),P[k][J].astype(np.float32));print(k,"cosine own preparation against archive: mean %.3f, lowest %.3f"%(q.mean(),q.min()),flush=True)
