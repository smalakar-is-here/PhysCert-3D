"""uiu: 40 exterior views per object, camera geometry of VoMP (Hammersley sphere, 40 deg FOV, fitted radius, Z up, unit cube).
usage: render40.py <shard> <n> <mesh glob root> <out dir> [limit]   Output <id>.npz: jpg (list of bytes), alpha (packed bits), c2w."""
import os,sys,io,math,hashlib,glob,time,gc
os.environ.setdefault("PYOPENGL_PLATFORM","egl")
import numpy as np,trimesh,pyrender
from PIL import Image
S,N,ROOT,OUT=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4];LIM=int(sys.argv[5]) if len(sys.argv)>5 else 10**9
K,SZ,FOV=40,518,math.radians(40);SEED=163056382637340268291568450002442245000811058277574926236476791
Y2Z=np.array([[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1.]])
LIGHTS=[(1.0,1.0,1.5,3.0),(-1.0,0.5,0.8,1.5),(0.0,-1.0,1.0,1.5),(0.0,0.0,-1.0,0.6)]
def rad_inv(n,v=0.0,b=0.5):
    while n>0: v+=(n%2)*b;n//=2;b/=2
    return v
def cams():
    d=hashlib.sha256(SEED.to_bytes((SEED.bit_length()+7)//8,"big")+b"\0"+b"0").digest();off=[(int.from_bytes(d[a:a+8],"big")+.5)/2**64 for a in (0,8)]
    for i in range(K):
        u=i/K+off[0]/K;v=rad_inv(i)+off[1];u=2*u if u<.25 else 2/3*u+1/3
        p=math.acos(1-2*u)-math.pi/2;y=v*2*math.pi
        f=np.array([math.cos(y)*math.cos(p),math.sin(y)*math.cos(p),math.sin(p)]);f/=np.linalg.norm(f)
        up=np.array([0,0,1.])-f[2]*f;up/=np.linalg.norm(up);yield f,np.cross(up,f),up
CAM=list(cams());R=pyrender.OffscreenRenderer(SZ,SZ)
def pose(f,h,u,r):
    m=np.eye(4);m[:3,0],m[:3,1],m[:3,2],m[:3,3]=h,u,f,f*r;return m
def one(path,out):
    sc=trimesh.load(path,force="scene",process=False);lo,hi=sc.bounds;s=(hi-lo).max()
    T=np.eye(4);T[:3,:3]/=s;T[:3,3]=-(lo+hi)/2/s;sc.apply_transform(Y2Z@T)
    P=np.concatenate([trimesh.transform_points(np.asarray(sc.geometry[n].vertices),t)[::max(1,len(sc.geometry[n].vertices)//20000)] for t,n in (sc.graph.get(k) for k in sc.graph.nodes_geometry)])
    ps=pyrender.Scene.from_trimesh_scene(sc,bg_color=[0,0,0,0],ambient_light=[.35]*3);J=[];A=[];C=[]
    for f,h,u in CAM:
        r=max(1.5,float((P@f+np.maximum(abs(P@h),abs(P@u))/(.97*math.tan(FOV/2))).max())+1e-6);m=pose(f,h,u,r)
        n=[ps.add(pyrender.PerspectiveCamera(yfov=FOV,znear=.01,zfar=10),pose=m)]
        a=math.atan2(f[1],f[0])+math.pi/2;Z=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
        for lx,ly,lz,I in LIGHTS:
            q=Z@np.array([lx,-ly,lz]);q=q/np.linalg.norm(q);w=np.array([0,0,1.]) if abs(q[2])<.99 else np.array([0,1.,0]);x=np.cross(w,q);x/=np.linalg.norm(x)
            n.append(ps.add(pyrender.DirectionalLight(intensity=I),pose=pose(q,x,np.cross(q,x),1)))
        n.append(ps.add(pyrender.PointLight(intensity=8.0),pose=m))
        c,d=R.render(ps);c=c[:,:,:3].copy();c[d==0]=0;b=io.BytesIO();Image.fromarray(c).save(b,"JPEG",quality=92,subsampling=0)
        J.append(np.frombuffer(b.getvalue(),np.uint8));A.append(np.packbits(d>0));C.append(m)
        for k in n: ps.remove_node(k)
    L=np.cumsum([0]+[len(j) for j in J]);np.savez(out+".t.npz",jpg=np.concatenate(J),off=L,alpha=np.array(A),c2w=np.array(C,np.float32),centre=(lo+hi)/2,scale=s);os.replace(out+".t.npz",out+".npz")
os.makedirs(OUT,exist_ok=True)
F=sorted(glob.glob(ROOT))[S::N];n=0
for p in F:
    i=p.split("/")[-2]
    if os.path.exists(f"{OUT}/{i}.npz"): continue
    t=time.time()
    try: one(p,f"{OUT}/{i}")
    except Exception as e: print("FAILED",i,type(e).__name__,e,flush=True)
    n+=1;gc.collect()
    if n%10==1: print(i,n,len(F),round(time.time()-t,1),"s",flush=True)
    if n>=LIM: break
print("RENDER_PASS",S,n,flush=True)
