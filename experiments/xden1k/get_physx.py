"""Resumable ranged download of PhysXNet.zip (GPL-3.0) with the checksum published by the host."""
import os,sys,time,hashlib,urllib.request,re
from concurrent.futures import ThreadPoolExecutor
U="https://huggingface.co/datasets/Caoza/PhysX-3D";O="PhysXNet.zip";C=64<<20
ptr=urllib.request.urlopen(U+"/raw/main/"+O,timeout=60).read().decode()
want=re.search(r"sha256:(\w+)",ptr)[1];size=int(re.search(r"size (\d+)",ptr)[1]);n=-(-size//C)
os.makedirs("parts",exist_ok=True);print(want,size,n,flush=True)
def g(k):
    p=f"parts/{k:04d}";a=k*C;b=min(size,a+C)-1
    for t in range(8):
        try:
            if os.path.exists(p) and os.path.getsize(p)==b-a+1: return 1
            d=urllib.request.urlopen(urllib.request.Request(U+"/resolve/main/"+O,headers={"Range":f"bytes={a}-{b}"}),timeout=120).read()
            if len(d)==b-a+1: open(p+".t","wb").write(d); os.replace(p+".t",p); return 1
        except Exception as e: time.sleep(5*(t+1))
    return 0
t0=time.time();ok=0
with ThreadPoolExecutor(6) as ex:
    for r in ex.map(g,range(n)):
        ok+=r
        if ok%20==0: print(ok,n,round(time.time()-t0),"s",flush=True)
if ok!=n: print("PHYSX_INCOMPLETE",ok,n);sys.exit(1)
h=hashlib.sha256()
with open(O,"wb") as f:
    for k in range(n):
        d=open(f"parts/{k:04d}","rb").read();h.update(d);f.write(d);os.remove(f"parts/{k:04d}")
print("PHYSX_OK" if h.hexdigest()==want else "PHYSX_BAD",h.hexdigest(),flush=True)
