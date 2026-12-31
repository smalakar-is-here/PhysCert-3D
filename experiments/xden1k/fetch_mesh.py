"""Download zhangjxx/XDen-1K at a pinned revision; verify size and (LFS) sha256 of every file."""
import urllib.request,json,os,hashlib,sys,time
from concurrent.futures import ThreadPoolExecutor
REV="d764f7e612e55bd2783761bbc441476f3fffdfe1";R="zhangjxx/XDen-1K";OUT=sys.argv[1]
def get(u,t=120): return urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"python-dataset-fetch"}),timeout=t)
sib=json.load(get(f"https://huggingface.co/api/datasets/{R}/revision/{REV}?blobs=true"))["siblings"]
# small files first so that formats can be read while meshes are still arriving
sib=sorted([f for f in sib if f["rfilename"].endswith("mesh.glb")],key=lambda f:f["rfilename"],reverse=True)
def one(f):
    p=os.path.join(OUT,f["rfilename"]);want=f.get("size");sha=(f.get("lfs") or {}).get("sha256")
    os.makedirs(os.path.dirname(p),exist_ok=True)
    for k in range(8):
        try:
            if not(os.path.exists(p) and os.path.getsize(p)==want):
                with get(f"https://huggingface.co/datasets/{R}/resolve/{REV}/{f['rfilename']}") as r,open(p+".prt2","wb") as o:
                    while b:=r.read(1<<20): o.write(b)
                os.replace(p+".prt2",p)
            h=hashlib.sha256()
            with open(p,"rb") as g:
                while b:=g.read(1<<20): h.update(b)
            if os.path.getsize(p)==want and (sha is None or h.hexdigest()==sha): return f["rfilename"],want,h.hexdigest(),"ok"
            os.remove(p)
        except Exception as e: err=repr(e);time.sleep(5*(k+1))
    return f["rfilename"],want,"","FAIL"
done=[]
with ThreadPoolExecutor(6) as ex:
    for i,r in enumerate(ex.map(one,sib)):
        done.append(r)
        if i%50==0: print(i,len(sib),r[0],flush=True)
with open(os.path.join(OUT,"MANIFEST_mesh.tsv"),"w") as o:
    for r in done:o.write("\t".join(map(str,r))+"\n")
print("DONE",len(done),"fail",sum(r[3]!="ok" for r in done),flush=True)
