"""uiu: SigLIP, CLIP and DINOv2-base embeddings of the household photos, same encoders and padding as the catalog photos (embed_gpu.py); photos first reduced to 256 px like the catalog archive. -> emb_h.npz"""
import os,glob,numpy as np,torch;from PIL import Image;from transformers import AutoModel,AutoImageProcessor
torch.set_num_threads(4);M=dict(siglip="google/siglip-so400m-patch14-384",clip="openai/clip-vit-large-patch14",dino="facebook/dinov2-base");I=sorted(os.path.basename(d) for d in glob.glob("pics/p/h*"));o={}
f=lambda i:Image.open(f"pics/p/{i}/v0.jpg").convert("RGB").resize((256,256),Image.LANCZOS)
for k,n in M.items():
    P=AutoImageProcessor.from_pretrained(n);N=AutoModel.from_pretrained(n).eval();e=[]
    with torch.inference_mode():
        for j in range(0,len(I),16):
            x=P(images=[f(i) for i in I[j:j+16]],return_tensors="pt")["pixel_values"];y=N(pixel_values=x).pooler_output if k=="dino" else N.get_image_features(pixel_values=x);y=y if torch.is_tensor(y) else y.pooler_output;e.append(y.numpy().astype(np.float16))
    o[k]=np.concatenate(e);print(k,o[k].shape,flush=True)
np.savez("emb_h.npz",ids=np.array(I),**o);print("EMB_H_END")
