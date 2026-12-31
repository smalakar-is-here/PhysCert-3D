"""PhysXNet (GPL-3.0) -> 64^3 part-density grids with PRISM's voxel rule (pitch = longest extent / 60, 300k surface samples, solid = not reachable from outside).
Per object <id>.npz: lab uint8 (0 outside, 1 empty space inside the outer surface, 2+k part k), dens (g/cm^3 per part), dim (cm, sorted), cat, names."""
import os,re,sys,io,json,time,struct,zlib,zipfile,tarfile,urllib.request
import numpy as np
from scipy import ndimage
from multiprocessing import Pool
N=20
U="https://huggingface.co/datasets/Caoza/PhysX-3D/resolve/main/PhysXNet.zip";SIZE=16306354206;t0=time.time()
z=zipfile.ZipFile("ext/physxnet/PhysXNet.zip");L=z.infolist();off={}
for i in L:
    if "/partseg/" in i.filename and i.filename.endswith(".obj"): off.setdefault(i.filename.split("/")[2],[]).append(i)
J={i.filename.split("/")[-1][:-5]:json.loads(z.read(i)) for i in L if i.filename.endswith(".json")}
ids=sorted((k for k in off if k in J),key=lambda k:off[k][0].header_offset);A_=ids;_z=[None]
def raw(i):
    if _z[0] is None: _z[0]=zipfile.ZipFile("ext/physxnet/PhysXNet.zip")
    return _z[0].read(i)
def obj(b):
    V=[];F=[]
    for l in b.decode("latin1").split("\n"):
        if l.startswith("v "): V.append(l[2:].split()[:3])
        elif l.startswith("f "):
            q=[int(x.split("/")[0]) for x in l[2:].split()]
            for k in range(1,len(q)-1): F.append((q[0],q[k],q[k+1]))
    return np.array(V,float).reshape(-1,3),np.array(F,int).reshape(-1,3)-1
def one(k):
    try:
        q=J[k];D={int(p["label"]):p for p in q["parts"]};P=[]
        for i in off[k]:
            n=int(i.filename.split("/")[-1][:-4])
            if n not in D: continue
            V,F=obj(raw(i));m=re.search(r"[\d.]+",str(D[n]["density"]))
            if len(F) and m: P.append((n,V[F],float(m[0])))
        if not P or len(P)>250: return k,"empty"
        X=np.concatenate([p[1].reshape(-1,3) for p in P]);l,h=X.min(0),X.max(0);ext=h-l;pit=ext.max()/60;o=(l+h)/2-pit*32;r=np.random.default_rng(0)
        ar=[.5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1) for _,t,_ in P];tot=sum(a.sum() for a in ar);surf=np.zeros((64,)*3,bool);M=[]
        for (n,t,d),a in zip(P,ar):
            c=max(2000,int(3e5*a.sum()/tot));f=np.searchsorted(np.cumsum(a),r.random(c)*a.sum()).clip(0,len(t)-1);u=np.sqrt(r.random(c));v=r.random(c)
            p=(1-u)[:,None]*t[f,0]+(u*(1-v))[:,None]*t[f,1]+(u*v)[:,None]*t[f,2];g=np.clip(np.floor((p-o)/pit).astype(int),0,63);s=np.zeros((64,)*3,bool);s[tuple(g.T)]=True;surf|=s
            b0,b1=g.min(0),g.max(0)+1;c_=np.pad(s[tuple(slice(x,y) for x,y in zip(b0,b1))],1);w=ndimage.label(~c_)[0];M.append((b0,(w!=w[0,0,0])[1:-1,1:-1,1:-1]))
        w=ndimage.label(~surf)[0];solid=w!=w[0,0,0];lab=solid.astype(np.uint8)
        for j in sorted(range(len(P)),key=lambda j:-M[j][1].sum()):
            b0,m=M[j];q_=lab[tuple(slice(x,x+y) for x,y in zip(b0,m.shape))];q_[m]=j+2
        lab[~solid]=0;dim=sorted((float(x) for x in re.findall(r"[\d.]+",str(q.get("dimension","")))[:3]),reverse=True)
        np.savez_compressed(f"ext/px_o/{k}.npz",lab=lab,dens=np.array([p[2] for p in P],np.float32),dim=np.array(dim,np.float32),ext=ext.astype(np.float32),cat=str(q.get("category")),names=np.array([str(D[p[0]]["name"])[:40] for p in P]),mat=np.array([str(D[p[0]]["material"])[:30] for p in P]));return k,"ok"
    except Exception as e: return k,type(e).__name__+str(e)[:80]
os.makedirs("ext/px_o",exist_ok=True);os.makedirs("ext/px",exist_ok=True)
import shutil
for S in map(int,sys.argv[1:]):
    if os.path.exists("ext/STOP_PX"): break
    if os.path.exists(f"ext/px/physx_{S:02d}.tar"): continue
    ids=[A_[int(len(A_)*S/N)+k] for k in range(int(len(A_)*(S+1)/N)-int(len(A_)*S/N))]
    with Pool(4) as p: R=list(p.imap_unordered(one,ids,chunksize=8))
    G=sorted(g for g in os.listdir("ext/px_o"))
    with tarfile.open(f"ext/px/physx_{S:02d}.t","w") as t: [t.add("ext/px_o/"+g,arcname=g) for g in G]
    os.replace(f"ext/px/physx_{S:02d}.t",f"ext/px/physx_{S:02d}.tar");[os.remove("ext/px_o/"+g) for g in G];print("SHARD",S,len(G),"of",len(ids),[x for x in R if x[1]!="ok"][:4],round(time.time()-t0),"s",flush=True)
