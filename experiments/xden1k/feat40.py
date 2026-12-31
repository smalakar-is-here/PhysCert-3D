"""H200, track E inputs from the 40 exterior views. Never reads a label. Resumable.
 python feat40.py            -> f40/<id>.npz
Per object: w (flat ids of filled-solid voxels), vomp (log10 rho, log10 E, nu), hid (VoMP hidden, PCA-32), vol (view-mean DINO, PCA-32),
 e (flat ids of exterior voxels), lift (visible-view DINO, PCA-64), nvis; glob (SigLIP mean of 40 views), photo (SigLIP).
PCA bases are fitted on development objects only (folds 0-2), without labels."""
import ctypes;_l=ctypes.CDLL("libcuda.so.1");_l.cuInit(0);_l.cuDevicePrimaryCtxSetFlags_v2(0,4)   # wait for the GPU without spinning (half a CPU core)
import os,sys,io,glob,json,time,math
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from safetensors.torch import load_file
from transformers import AutoModel
D="cuda";torch.cuda.set_per_process_memory_fraction(.5);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=True
snap=lambda r:glob.glob("hf/hub/models--"+r.replace("/","--")+"/snapshots/*")[0]
W="vomp_w/vomp_1_1/"
class Block(nn.Module):
    def __init__(s,c=768,h=12):
        super().__init__();s.h=h;s.attn=nn.ModuleDict({"to_qkv":nn.Linear(c,3*c),"to_out":nn.Linear(c,c)})
        s.mlp=nn.ModuleDict({"mlp":nn.Sequential(nn.Linear(c,4*c),nn.GELU(approximate="tanh"),nn.Linear(4*c,c))})
    def forward(s,x,pad,mask):                                   # pad: (windows, max) row index or -1
        n=lambda t:F.layer_norm(t.float(),t.shape[-1:],eps=1e-6).to(t.dtype)
        q=s.attn["to_qkv"](n(x))[pad.clamp_min(0)].view(*pad.shape,3,s.h,-1).permute(2,0,3,1,4)
        o=F.scaled_dot_product_attention(q[0],q[1],q[2],attn_mask=mask[:,None,None]).transpose(1,2).flatten(2)
        y=o.new_zeros(x.shape);y[pad[mask]]=o[mask];x=x+s.attn["to_out"](y);return x+s.mlp["mlp"](n(x))
class Geo(nn.Module):
    """VoMP geometry transformer (released weights) with plain padded window attention; window 8, shift 4 on odd blocks."""
    def __init__(s):
        super().__init__();s.input_layer=nn.Linear(1024,768);s.blocks=nn.ModuleList(Block() for _ in range(12));s.out_layer=nn.Linear(768,4)
    def win(s,c,sh):
        k=(c+sh)//8;k=(k[:,0]*81+k[:,1]*9+k[:,2]);o=torch.argsort(k,stable=True);_,n=torch.unique_consecutive(k[o],return_counts=True)
        r=torch.repeat_interleave(torch.arange(len(n),device=c.device),n);st=torch.cumsum(n,0)-n;p=torch.full((len(n),int(n.max())),-1,device=c.device)
        p[r,torch.arange(len(o),device=c.device)-st[r]]=o;return p,p>=0
    def forward(s,x,c):
        f=1/(10000**(torch.arange(128,device=c.device).float()/128));a=c.reshape(-1).float()[:,None]*f;pe=torch.cat([a.sin(),a.cos()],1).view(len(c),-1)
        h=s.input_layer(x)+pe;w=[s.win(c,0),s.win(c,4)]
        with torch.autocast(D,torch.bfloat16):
            for i,b in enumerate(s.blocks): h=b(h,*w[i%2])
        h=h.float();h=F.layer_norm(h,h.shape[-1:]);return s.out_layer(h)[:,:2],h
class Res(nn.Module):
    def __init__(s,w=256):super().__init__();s.norm1=nn.LayerNorm(w);s.norm2=nn.LayerNorm(w//2);s.down=nn.Linear(w,w//2);s.up=nn.Linear(w//2,w)
    def forward(s,x):return x+s.up(F.silu(s.norm2(s.down(F.silu(s.norm1(x))))))
class Dec(nn.Module):
    def __init__(s):super().__init__();s.dec_in=nn.Linear(2,256);s.decoder=nn.Sequential(*[Res() for _ in range(3)]);s.out_E=nn.Linear(256,1);s.out_nu=nn.Linear(256,1);s.out_rho=nn.Linear(256,1)
    def forward(s,z):h=s.decoder(F.silu(s.dec_in(z)));return torch.cat([s.out_E(h),s.out_nu(h),s.out_rho(h)],1)
sd=torch.load(W+"geometry_transformer.pt",map_location="cpu",weights_only=True);sd=sd.get("model",sd) if isinstance(sd,dict) and "model" in sd else sd
geo=Geo();print("geo",geo.load_state_dict({k:v.float() for k,v in sd.items()},strict=True));geo=geo.to(D).eval()
md=load_file(W+"matvae.safetensors");dec=Dec();r=dec.load_state_dict({k:v for k,v in md.items()},strict=False);print("matvae missing",r.missing_keys,"unused",len(r.unexpected_keys));dec=dec.to(D).eval()
N=json.load(open(W+"normalization_params.json"));lg=math.log10
def phys(y):return torch.stack([y[:,2]*(lg(N["rho_max"])-lg(N["rho_min"]))+lg(N["rho_min"]),y[:,0]*(lg(N["E_max"])-lg(N["E_min"]))+lg(N["E_min"]),y[:,1]*(N["nu_max"]-N["nu_min"])+N["nu_min"]],1)
dino=AutoModel.from_pretrained(snap("facebook/dinov2-with-registers-large"),torch_dtype=torch.float32).to(D).eval()
sl=AutoModel.from_pretrained(snap("google/siglip-so400m-patch14-384"),torch_dtype=torch.float16).to(D).eval()
MU=torch.tensor([.485,.456,.406],device=D).view(1,3,1,1);SD=torch.tensor([.229,.224,.225],device=D).view(1,3,1,1)
Y2Z=np.array([[1,0,0],[0,0,-1],[0,1,0.]]);FOC=1/math.tan(math.radians(20));B26=ndimage.generate_binary_structure(3,3)
from torchvision.io import decode_jpeg,ImageReadMode
def jpg(b): return torch.tensor(np.stack([np.asarray(Image.open(io.BytesIO(x)).convert('RGB')) for x in b]),device=D).permute(0,3,1,2)
def sig(x):                                                     # x: n,3,h,w in [0,1]; SigLIP preprocessing on the GPU (384 px bicubic, mean .5, std .5)
    p=((F.interpolate(x,(384,384),mode="bicubic",antialias=True,align_corners=False).clamp(0,1)-.5)/.5).half();return F.normalize(sl.vision_model(pixel_values=p).pooler_output.float(),dim=-1).mean(0)
def photo(i):
    p=f"photo/{i}.jpg"
    if not os.path.exists(p): return torch.zeros(1152,device=D)
    m=Image.open(p);m.draft("RGB",(1200,1200));x=torch.tensor(np.asarray(m.convert("RGB")),device=D).permute(2,0,1)[None].float()/255
    return sig(x)
def compute(i):
    with np.load(f"obj/{i}/grid.npz") as z:g={k:z[k] for k in z.files}
    with np.load(f"v40/{i}.npz") as z:v={k:z[k] for k in z.files}
    v["centre"]=g["origin"]+float(g["pitch"])*32;v["scale"]=float(g["extents"].max())      # grid frame (metres); the renders use the unit cube of the same box
    ims=jpg([v["jpg"][a:b].tobytes() for a,b in zip(v["off"][:-1],v["off"][1:])])
    A=torch.tensor(np.unpackbits(v["alpha"],axis=1)[:,:518*518].reshape(len(ims),1,518,518),device=D).float();X=ims.float()/255*A
    with torch.autocast(D,torch.bfloat16):
        o=[dino(pixel_values=x,output_hidden_states=True).hidden_states[-1] for x in ((X-MU)/SD).split(5)]
    T=torch.cat(o).float()[:,5:].transpose(1,2).reshape(len(ims),1024,37,37)                          # pre-norm patch tokens, as in VoMP
    solid=ndimage.binary_fill_holes(g["solid"]);w=np.flatnonzero(solid);e=np.flatnonzero(solid&ndimage.binary_dilation(~solid,B26))
    toZ=lambda idx:((g["origin"]+(np.stack(np.unravel_index(idx,(64,)*3),1)+.5)*float(g["pitch"])-v["centre"])/float(v["scale"]))@Y2Z.T
    c=(np.indices((64,)*3).reshape(3,-1).T+.5)/64-.5;q=np.floor((c@Y2Z*float(v["scale"])+v["centre"]-g["origin"])/float(g["pitch"])).astype(int);ok=((q>=0)&(q<64)).all(1);oc=np.zeros(64**3,bool);oc[ok]=solid[tuple(q[ok].T)]
    cu=np.flatnonzero(oc);cu=cu if len(cu)<=32768 else np.sort(np.random.default_rng(0).choice(cu,32768,replace=False));ci=np.stack(np.unravel_index(cu,(64,)*3),1)
    M=torch.tensor(v["c2w"],device=D)
    def proj(P):
        P=torch.tensor(P,device=D).float();cam=torch.einsum("vij,vnj->vni",M[:,:3,:3].transpose(1,2),P[None]-M[:,None,:3,3]);z=-cam[...,2]
        return torch.stack([FOC*cam[...,0]/z,-FOC*cam[...,1]/z],-1),z
    def mean(P,vis=None):
        S=0;Q=0
        for a in range(0,len(P),8192):
            uv,z=proj(P[a:a+8192]);wt=F.grid_sample(A,uv[:,:,None],align_corners=False)[:,0,:,0]*(z>0)*(uv.abs()<=1).all(-1)
            if vis is not None: wt=wt*vis[:,a:a+8192]
            s=0
            for k in range(0,len(M),10): s=s+(F.grid_sample(T[k:k+10],uv[k:k+10,:,None],align_corners=False)[...,0]*wt[k:k+10,None]).sum(0)
            yield (s/wt.sum(0).clamp_min(1e-6)).T,(wt>.5).sum(0)
    uv0,_=proj(toZ(e));cov=float(F.grid_sample(A,uv0[:,:,None],align_corners=False).mean());assert cov>.3 and len(cu)>.4*min(len(w),32768),(i,cov,len(cu),len(w));(cov<.75) and print('thin',i,round(cov,3),len(w),flush=True)   # exterior voxels must fall on the silhouettes
    fv=torch.cat([x for x,_ in mean(c[cu])]);lat,h=geo(fv.half().float(),torch.tensor(ci,device=D));mat=phys(dec(lat))
    # visible exterior voxels: z-buffer over the exterior voxels themselves (PRISM rule, 1.5 voxel cells, two voxel tolerance)
    Pe=toZ(e);uv,z=proj(Pe);pitch=float(g["pitch"])/float(v["scale"]);vis=[]
    for k in range(len(M)):
        cell=max(2.,1.5*259*FOC*pitch/float(z[k].median()));n=int(518/cell)+3;p=((uv[k]+1)*259/cell).long().clamp(0,n-1);f=p[:,1]*n+p[:,0]
        zb=torch.full((n*n,),1e9,device=D).scatter_reduce(0,f,z[k],"amin");vis.append(z[k]<=zb[f]+2*pitch)
    L=list(mean(Pe,torch.stack(vis)));lift=torch.cat([x for x,_ in L]);nv=torch.cat([x for _,x in L])
    near=cKDTree(ci).query(((toZ(w)+.5)*64)-.5)[1];near=torch.tensor(near,device=D)
    ph=photo(i)
    return dict(cov=cov,w=w,e=e,near=near,mat=mat,h=h,fv=fv,lift=F.layer_norm(lift,(1024,)),nv=nv,glob=sig(X),photo=ph)
BAD=set();os.makedirs("f40",exist_ok=True);folds=json.load(open("object_folds.json"))["folds"]["xden"]
def ready():return sorted((p[4:-4] for p in glob.glob("v40/[0-9]*.npz") if p[4:-4] in folds and p[4:-4] not in BAD and os.path.exists(f"obj/{p[4:-4]}/grid.npz") and not os.path.exists(f"f40/{p[4:-4]}.npz")),key=lambda i:(folds[i]>2,int(i)))
if len(sys.argv)>1:                                               # smoke test on named objects
    for i in sys.argv[1:]:
        t=time.time();u=time.process_time();r=compute(i);print('cpu',round(time.process_time()-u,2));m=r["mat"].cpu().numpy();print(i,"solid",len(r["w"]),"ext",len(r["e"]),"rho q",np.round(10**np.quantile(m[:,0],[.05,.25,.5,.75,.95])),"logE",np.round(np.quantile(m[:,1],[.05,.5,.95]),2),"nu",np.round(np.quantile(m[:,2],[.05,.5,.95]),3),"cover",round(r["cov"],3),"unseen",float((r["nv"]==0).float().mean()),round(time.time()-t,2),"s",round(torch.cuda.max_memory_allocated()/1e9,1),"GB")
    sys.exit()
if not os.path.exists("pca40.pt"):                                # label-free bases, development objects only
    while len([i for i in ready() if folds[i]<3])<60: time.sleep(10)
    S={"h":[],"fv":[],"lift":[]};G=torch.Generator(device=D).manual_seed(0)
    dev=[i for i in ready() if folds[i]<3];dev=[dev[k] for k in np.random.default_rng(0).permutation(len(dev))[:60]]
    for i in dev:
        try: r=compute(i)
        except Exception as ex: print('FAILED pca',i,type(ex).__name__,str(ex)[:120],flush=True);torch.cuda.empty_cache();continue
        for k in S: x=r[k] if k!="lift" else r[k][r["nv"]>0];S[k].append(x[torch.randint(len(x),(800,),generator=G,device=D)])
    B={}
    for k,n in (("h",32),("fv",32),("lift",64)):
        x=torch.cat(S[k]);m=x.mean(0);_,s,V=torch.linalg.svd(x-m,full_matrices=False);B[k]=(m.cpu(),V[:n].T.cpu(),float(s[0]/len(x)**.5));print(k,"explained",round(float((s[:n]**2).sum()/(s**2).sum()),3),flush=True)
    torch.save({"B":B,"fit_ids":dev},"pca40.pt")
B={k:(m.to(D),V.to(D),s) for k,(m,V,s) in torch.load("pca40.pt",weights_only=False)["B"].items()}
pr=lambda k,x:((x-B[k][0])@B[k][1]/B[k][2]).half().cpu().numpy();idle=0
while True:
    R=ready()
    for n,i in enumerate(R):
        t=time.time()
        try: r=compute(i)
        except Exception as ex: BAD.add(i);print('FAILED',i,type(ex).__name__,str(ex)[:160],flush=True);torch.cuda.empty_cache();continue
        l=pr("lift",r["lift"]);l[(r["nv"]==0).cpu().numpy()]=0
        np.savez(f"f40/t_{i}.npz",w=r["w"].astype(np.int32),vomp=r["mat"][r["near"]].half().cpu().numpy(),hid=pr("h",r["h"])[r["near"].cpu().numpy()],vol=pr("fv",r["fv"])[r["near"].cpu().numpy()],e=r["e"].astype(np.int32),lift=l,nvis=r["nv"].cpu().numpy().astype(np.uint8),glob=r["glob"].cpu().numpy(),photo=r["photo"].cpu().numpy());os.replace(f"f40/t_{i}.npz",f"f40/{i}.npz")
        if n%20==0: print(i,n,len(R),'cover',round(r['cov'],3),round(time.time()-t,2),"s",flush=True)
    if len(glob.glob("f40/[0-9]*.npz"))+len(BAD)>=835 or os.path.exists("STOP40"): break
    time.sleep(10)
print("F40_DONE",len(glob.glob("f40/[0-9]*.npz")),flush=True)
