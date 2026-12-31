"""H200: public encoders (DINOv2-L, SigLIP so400m-384) and the XDen-1K photos, pinned revision. No labels are downloaded here."""
import os,json,urllib.request,time; from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download
for r in ("facebook/dinov2-large","google/siglip-so400m-patch14-384"):
    print(r,snapshot_download(r,allow_patterns=["*.json","model.safetensors","*.model","*.txt"]),flush=True)
REV="d764f7e612e55bd2783761bbc441476f3fffdfe1";U="https://huggingface.co/datasets/zhangjxx/XDen-1K/resolve/"+REV+"/"
S=[f for f in json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/zhangjxx/XDen-1K/revision/{REV}?blobs=true",timeout=60))["siblings"] if f["rfilename"].endswith("ori_image.jpg")]
os.makedirs("photo",exist_ok=True)
def g(f):
    p="photo/"+f["rfilename"].split("/")[1]+".jpg"
    for k in range(6):
        try:
            if not(os.path.exists(p) and os.path.getsize(p)==f["size"]): open(p,"wb").write(urllib.request.urlopen(U+f["rfilename"],timeout=60).read())
            if os.path.getsize(p)==f["size"]: return 1
        except Exception: time.sleep(4*(k+1))
    return 0
with ThreadPoolExecutor(6) as ex: print("PHOTOS",sum(ex.map(g,S)),"of",len(S),flush=True)
