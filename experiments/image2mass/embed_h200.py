"""H200: the same embeddings as embed_h.py (household photos; SigLIP, CLIP, DINOv2-base), half precision like the catalog embeddings (embed_gpu.py). -> /dev/shm/pc3d_xden/emb_h.npz"""
import os,glob,time,numpy as np,torch;from PIL import Image;from transformers import AutoModel,AutoImageProcessor
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.14);V="/dev/shm/pc3d_xden/pics/p";I=sorted(os.path.basename(d) for d in glob.glob(V+"/h*"));o={};T=time.time()
S=glob.glob("/home/suza/physcert3d_paper2/xden/hf/hub/models--google--siglip-so400m-patch14-384/snapshots/*")[0];M=dict(siglip=S,clip="openai/clip-vit-large-patch14",dino="facebook/dinov2-base")
f=lambda i:Image.open(f"{V}/{i}/v0.jpg").convert("RGB").resize((256,256),Image.LANCZOS)
for k,n in M.items():
    P=AutoImageProcessor.from_pretrained(n);N=AutoModel.from_pretrained(n,torch_dtype=torch.float16).eval()
    if hasattr(N,"text_model"): del N.text_model
    N=N.to("cuda");e=[]
    with torch.inference_mode():
        for j in range(0,len(I),8):
            x=P(images=[f(i) for i in I[j:j+8]],return_tensors="pt")["pixel_values"].to("cuda",torch.float16);y=N(pixel_values=x).pooler_output if k=="dino" else N.get_image_features(pixel_values=x);y=y if torch.is_tensor(y) else y.pooler_output;e.append(y.float().cpu().numpy().astype(np.float16))
    o[k]=np.concatenate(e);print(k,o[k].shape,round(time.time()-T),"s",flush=True);del N;torch.cuda.empty_cache()
np.savez("/dev/shm/pc3d_xden/emb_h.npz",ids=np.array(I),**o);print("EMB_H_END")
