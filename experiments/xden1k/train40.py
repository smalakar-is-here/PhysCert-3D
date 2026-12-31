"""H200, track E: 3D networks on 64^3 voxels for the density field of XDen-1K. Development folds only (0-2), three-fold out-of-fold.
 python train40.py <run name> key=value ...      -> runs/<name>/{oof.npz,log.json}
heads: 'plain' (one relative density per voxel) or 'slot' (K part slots + one empty slot: rho(x)=sum_k a_k(x) r_k, a=softmax)."""
import os,sys,json,time,math,glob
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from scipy import ndimage
from slots import part_loss
D="cuda";torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM","0.95")));torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
C=dict(head="plain",ep=60,bs=8,lr=1e-3,wd=.05,ch=32,lc=20.,li=3.,seeds=1,seed0=0,K=16,drop=.1,cdrop=.1,vomp=1,lift=1,glob=1,photo=1,init="",folds="012",final=0,ema=.999,tag="",aug=1,lp=.5,clip=8.)
name=sys.argv[1]
for a in sys.argv[2:]: k,v=a.split("=");C[k]=type(C[k])(v)
FO=json.load(open("object_folds.json"))["folds"]["xden"];OUT=f"runs/{name}";os.makedirs(OUT,exist_ok=True);t0=time.time()
Z=64;AX=torch.stack(torch.meshgrid(*[torch.arange(Z)+.5]*3,indexing="ij"),-1).reshape(-1,3).to(D)
def load(i,ref=True):
    with np.load(f"obj/{i}/grid.npz") as z:pitch=float(z["pitch"]);ext=z["extents"].copy();org=z["origin"].copy()
    with np.load(f"f40/{i}.npz") as z:f={k:z[k] for k in z.files}
    w=f["w"];s=np.zeros(Z**3,bool);s[w]=True;V=s.reshape(Z,Z,Z);dep=ndimage.distance_transform_edt(V);e=np.zeros(Z**3,bool);e[f["e"]]=True
    seen=f["e"][f["nvis"]>0];q=np.zeros(Z**3,bool);q[seen]=True;dn,ix=ndimage.distance_transform_edt(~q.reshape(Z,Z,Z),return_indices=True);row=np.zeros(Z**3,np.int32);row[f["e"]]=np.arange(len(f["e"]))
    near=row[np.ravel_multi_index(ix,(Z,)*3).ravel()[w]];x=np.stack(np.unravel_index(w,(Z,)*3),1)+.5;lo,hi=x.min(0)-.5,x.max(0)+.5;c=x.mean(0);rg=np.sqrt(((x-c)**2).sum(1).mean())
    d=dep.ravel()[w];vm=f["vomp"].astype(np.float32)
    geo=np.c_[e[w],d/10,d/d.max(),np.log(d*pitch+1e-4)+5,dn.ravel()[w]/10,(ndimage.uniform_filter(V.astype(np.float32),11,mode="constant")).ravel()[w],(ndimage.uniform_filter(V.astype(np.float32),21,mode="constant")).ravel()[w]].astype(np.float32)
    mat=np.c_[vm[:,0]-vm[:,0].mean(),vm[:,0]-3,(vm[:,1]-9)/2,(vm[:,2]-.35)*10].astype(np.float32)
    se=np.sort(ext)[::-1];desc=np.array([*np.log(se),np.log(len(w)*pitch**3),np.log(e.sum()*pitch**2),np.log(len(w)/np.prod((ext/pitch).clip(1))),np.log(d.max()*pitch),np.log(d.mean()*pitch),np.log(se[2]/se[0]),np.log(se[1]/se[0])],np.float32)
    o=dict(id=i,w=torch.tensor(w).long(),geo=torch.tensor(geo).half(),mat=torch.tensor(mat).half(),hid=torch.tensor(np.c_[f["hid"],f["vol"]]).half(),lift=torch.tensor(f["lift"]).half(),near=torch.tensor(near).long(),glob=torch.tensor(np.r_[f["glob"],f["photo"]]).float(),desc=torch.tensor(desc),
        c=torch.tensor(c).float(),rg=float(rg),half=torch.tensor((hi-lo)/2).float(),mid=torch.tensor((hi+lo)/2).float(),pitch=pitch,diag=float(np.linalg.norm(ext)))
    if ref:
        with np.load(f"ref/{i}.npz") as z:r={k:z[k] for k in z.files}
        rho=r["rho"].astype(np.float64).ravel()[w];o.update(y=torch.tensor(np.clip(rho/rho.mean(),0,C["clip"])).float(),yraw=torch.tensor(rho/rho.sum()).float(),com=torch.tensor((r["com"]-org)/pitch).float(),I=torch.tensor(r["inertia"]/float(r["mass_kg"])/pitch**2).float(),iou=float(r["iou"]),mass=float(r["mass_kg"]))
        if os.path.exists(f"parts/{i}.npz"):
            with np.load(f"parts/{i}.npz") as z:o["lab"]=torch.tensor(z["lab"].ravel()[w]).long();o["pd"]=torch.tensor(np.r_[0,z["dens"]*1000/rho.mean()]).float()
    return {k:(v.to(D) if torch.is_tensor(v) else v) for k,v in o.items()}
def moments(q,x):
    c=(q[:,None]*x).sum(0);r=x-c;return c,torch.eye(3,device=D)*(q*(r**2).sum(1)).sum()-torch.einsum("n,na,nb->ab",q,r,r)
def score(d,o):                                  # PRISM definitions (com_pct, inertia_log, l1)
    q=d.double()/d.double().sum();c,I=moments(q,AX[o["w"]].double());a=torch.linalg.eigvalsh(I);b=torch.linalg.eigvalsh(o["I"].double())
    return [float((c-o["com"]).norm()*o["pitch"]/o["diag"]*100),float((a/b).log().abs().mean()),float((q-o["yraw"]).abs().sum())]
# ---- network
from torch.utils.checkpoint import checkpoint
class GN(nn.GroupNorm):                          # normalisation in the working precision (saves memory at 64^3)
    def forward(s,x):
        with torch.autocast(D,enabled=False): return F.group_norm(x,s.num_groups,s.weight.to(x.dtype),s.bias.to(x.dtype),s.eps)
class RB(nn.Module):
    def __init__(s,a,b,g,p=0.):
        super().__init__();s.n1=GN(8,a);s.c1=nn.Conv3d(a,b,3,padding=1);s.n2=GN(8,b);s.c2=nn.Conv3d(b,b,3,padding=1);s.f=nn.Linear(g,2*b);s.k=nn.Conv3d(a,b,1) if a!=b else nn.Identity();s.p=nn.Dropout3d(p);nn.init.zeros_(s.c2.weight);nn.init.zeros_(s.c2.bias);nn.init.zeros_(s.f.weight);nn.init.zeros_(s.f.bias)
    def forward(s,x,g):
        h=s.c1(F.silu(s.n1(x)));a,b=s.f(g)[:,:,None,None,None].chunk(2,1);return s.k(x)+s.c2(s.p(F.silu(s.n2(h)*(1+a)+b)))
class Att(nn.Module):
    def __init__(s,c,h=6,p=0.):super().__init__();s.n=nn.LayerNorm(c);s.a=nn.MultiheadAttention(c,h,dropout=p,batch_first=True);s.m=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,3*c),nn.GELU(),nn.Dropout(p),nn.Linear(3*c,c))
    def forward(s,x,m=None):q=s.n(x);x=x+s.a(q,q,q,need_weights=False,key_padding_mask=m)[0];return x+s.m(x)
class Net(nn.Module):
    def __init__(s):
        super().__init__();c=C["ch"];w=[c,2*c,4*c,6*c];g=128;p=C["drop"];s.nG,s.nM,s.nH,s.nL=7,4,64,64
        s.sg=nn.Linear(s.nG+9,c);s.sm=nn.Linear(s.nM+1,c);s.sh=nn.Linear(s.nH+1,c);s.sl=nn.Linear(s.nL+1,c)
        s.g1=nn.Sequential(nn.Linear(2304,g),nn.Dropout(.3));s.g2=nn.Linear(10,g);s.gm=nn.Sequential(nn.SiLU(),nn.Linear(g,g),nn.SiLU());s.miss=nn.Parameter(torch.zeros(g))
        s.d=nn.ModuleList();s.u=nn.ModuleList();a=c
        for i,b in enumerate(w): s.d.append(nn.ModuleList([RB(a,b,g,p),RB(b,b,g,p)]));a=b
        s.pos=nn.Parameter(torch.randn(1,512,w[3])*.02);s.att=nn.ModuleList(Att(w[3],6,p) for _ in range(3))
        for i in (2,1,0): s.u.append(nn.ModuleList([RB(w[i+1]+w[i],w[i],g,p),RB(w[i],w[i],g,p)]))
        s.o=nn.Sequential(GN(8,c),nn.SiLU())
        if C["head"]=="plain": s.h=nn.Conv3d(c,1,1);nn.init.zeros_(s.h.weight);nn.init.constant_(s.h.bias,.55)
        else:
            t=w[3];K=C["K"];s.q=nn.Parameter(torch.randn(1,K,t)*.5);s.ca=nn.ModuleList(nn.MultiheadAttention(t,6,dropout=p,batch_first=True) for _ in range(3));s.sa=nn.ModuleList(Att(t,6,p) for _ in range(3));s.kn=nn.LayerNorm(t);s.me=nn.Sequential(nn.LayerNorm(t),nn.Linear(t,t),nn.GELU(),nn.Linear(t,c));s.re=nn.Sequential(nn.LayerNorm(t),nn.Linear(t,1));s.vo=nn.Conv3d(c,c,1);s.air=nn.Conv3d(c,1,1);nn.init.zeros_(s.re[1].weight);nn.init.constant_(s.re[1].bias,0.);nn.init.zeros_(s.air.weight);nn.init.constant_(s.air.bias,-3.)
    def forward(s,B,tr):
        n=len(B);X=torch.zeros(n,Z**3,C["ch"],device=D)
        keep=lambda p:1. if not tr or torch.rand(())>=p else 0.
        G=[]
        for b,o in enumerate(B):
            x=AX[o["w"]];pos=torch.cat([(x-o["mid"])/o["half"],((x-o["mid"])/o["half"]).abs(),(x-o["c"])/o["rg"]],1);f=s.sg(torch.cat([o["geo"].float(),pos],1));has="lift" in o
            for on,mod,key in ((C["vomp"],s.sm,"mat"),(C["vomp"],s.sh,"hid"),(C["lift"],s.sl,"lift")):
                k=keep(C["cdrop"])*on*has
                if k: v=o[key].float();v=v[o["near"]] if key=="lift" else v;f=f+mod(torch.cat([v,torch.ones(len(v),1,device=D)],1))
                else: f=f+mod.bias
            X[b,o["w"]]=f.to(X.dtype);gl=keep(C["cdrop"])*C["glob"]*has
            G.append((s.g1(o["glob"][None]*torch.cat([torch.ones(1152),torch.full((1152,),float(C["photo"]))]).to(D)*24)[0] if gl else s.miss)+s.g2(o["desc"]))
        g=s.gm(torch.stack(G));x=X.transpose(1,2).reshape(n,-1,Z,Z,Z).to(torch.bfloat16)
        S=[]
        for i,l in enumerate(s.d):
            for r in l: x=checkpoint(r,x,g,use_reentrant=False) if tr and i<1 else r(x,g)
            if i<3: S.append(x);x=F.avg_pool3d(x,2)
        h=x.flatten(2).transpose(1,2)+s.pos
        for a in s.att: h=a(h)
        x=h.transpose(1,2).view_as(x)
        for i,l in enumerate(s.u):
            x=F.interpolate(x,scale_factor=2,mode="nearest");x=torch.cat([x,S.pop()],1)
            for r in l: x=checkpoint(r,x,g,use_reentrant=False) if tr and i==2 else r(x,g)
        x=s.o(x)
        if C["head"]=="plain": y=s.h(x).flatten(1).float();return [F.softplus(y[b][o["w"]])+.02 for b,o in enumerate(B)],None
        q=s.q.expand(n,-1,-1);m=s.kn(h)
        for c,a in zip(s.ca,s.sa): q=q+c(q,m,m,need_weights=False)[0];q=a(q)
        E=s.me(q).float();R=(s.re(q)[...,0].float()).clamp(-5,3).exp();v=s.vo(x).flatten(2).float();ar=s.air(x).flatten(1).float();d=[];A=[]
        for b,o in enumerate(B):
            l=torch.cat([ar[b][o["w"]][None],E[b]@v[b][:,o["w"]]/math.sqrt(E.shape[-1])]);a=l.softmax(0);d.append((a[1:]*R[b][:,None]).sum(0)+.005);A.append((l,R[b]))
        return d,A
def sym(o,k):
    """The 8 symmetries that keep the vertical axis (Y): optional x flip, then k quarter turns; acts on voxel index and targets."""
    if k==0: return o
    M=torch.eye(3,device=D)
    if k&4: M=torch.diag(torch.tensor([-1.,1,1],device=D))@M
    for _ in range(k&3): M=torch.tensor([[0.,0,1],[0,1,0],[-1,0,0]],device=D)@M
    r=dict(o);f=lambda p:(p-32)@M.T+32;x=f(AX[o["w"]]);i=(x-.5).round().long();r["w"]=(i[:,0]*Z+i[:,1])*Z+i[:,2];r["c"]=f(o["c"]);r["mid"]=f(o["mid"]);r["half"]=(M.abs()@o["half"])
    if "com" in o: r["com"]=f(o["com"]);r["I"]=M@o["I"]@M.T
    return r
def loss_fn(d,A,B):
    L=0;st=np.zeros(3)
    for b,(p,o) in enumerate(zip(d,B)):
        r=p/p.mean();q=p/p.sum();c,I=moments(q,AX[o["w"]]);v=(r-o["y"]).abs().mean()+((r-o["y"])**2).mean();lc=(c-o["com"]).norm()*o["pitch"]/o["diag"];li=(I-o["I"]).norm()/o["I"].norm();L=L+o["iou"]*(v+C["lc"]*lc+C["li"]*li);st+=[float(v),float(lc)*100,float(li)]
    return L/len(B),st/len(B)
def fit(tr,seed,log):
    torch.manual_seed(seed);rs=np.random.default_rng(seed);net=Net().to(D)
    if C["init"]:
        sd=torch.load(C["init"],weights_only=True);own=net.state_dict();ok={k:v for k,v in sd.items() if k in own and own[k].shape==v.shape};net.load_state_dict(ok,strict=False);log(f"init {len(ok)}/{len(own)}")
    dec=[p for p in net.parameters() if p.ndim>1];nod=[p for p in net.parameters() if p.ndim<=1];opt=torch.optim.AdamW([{"params":dec,"weight_decay":C["wd"]},{"params":nod,"weight_decay":0}],C["lr"],betas=(.9,.98));n=math.ceil(len(tr)/C["bs"])*C["ep"];sch=torch.optim.lr_scheduler.OneCycleLR(opt,C["lr"],total_steps=n,pct_start=.15,final_div_factor=100)
    ema={k:v.detach().clone() for k,v in net.state_dict().items()};t=0
    for e in range(C["ep"]):
        net.train();P=rs.permutation(len(tr));S=np.zeros(3);m=0
        for a in range(0,len(P),C["bs"]):
            B=[sym(tr[j],int(rs.integers(8)) if C["aug"] else 0) for j in P[a:a+C["bs"]]]
            with torch.autocast(D,torch.bfloat16): d,A=net(B,True)
            L,s=loss_fn(d,A,B);L=L+C["lp"]*part_loss(A,B) if A is not None and C["lp"] else L;opt.zero_grad(set_to_none=True);L.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();sch.step();t+=1;S+=s;m+=1;k=min(C["ema"],(1+t)/(10+t))
            with torch.no_grad():
                for x,v in net.state_dict().items(): ema[x].lerp_(v,1-k) if v.is_floating_point() else ema[x].copy_(v)
        if e%10==9 or e==0: log(f"  ep {e+1} voxel {S[0]/m:.3f} com {S[1]/m:.2f}% inertia {S[2]/m:.3f} {time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
    net.load_state_dict(ema);return net.eval()
@torch.no_grad()
def pred(net,o):
    s=0
    for a in (0,4):
        with torch.autocast(D,torch.bfloat16): d,_=net([sym(o,k) for k in range(a,a+4)],False)
        s=s+sum(x/x.mean() for x in d)
    return s/8
if __name__=="__main__":
    def log(x): print(x,flush=True);open(OUT+"/log.txt","a").write(x+"\n")
    ids=sorted((i for i in FO if FO[i]<3 and os.path.exists(f"f40/{i}.npz") and os.path.exists(f"ref/{i}.npz")),key=int);log(json.dumps(C)+f" n={len(ids)}")
    cf="/dev/shm/pc3d_xden/cache_dev.pt";os.makedirs("/dev/shm/pc3d_xden",exist_ok=True)
    if os.path.exists(cf) and (c_:=torch.load(cf,map_location=D,weights_only=False))["ids"]==ids: O=c_["O"]
    else: O=[load(i) for i in ids];torch.save({"ids":ids,"O":O},cf+".t");os.replace(cf+".t",cf)
    log(f"loaded {time.time()-t0:.0f}s {torch.cuda.memory_allocated()/1e9:.1f}GB");fo=np.array([FO[i] for i in ids])
    U=np.array([score(torch.ones(len(o["w"]),device=D),o) for o in O]);P=[0]*len(O);NS=C["seeds"]
    for f in map(int,C["folds"]):
        for s in range(C["seed0"],C["seed0"]+NS):
            net=fit([o for o,k in zip(O,fo) if k!=f],100*s+f,log);R=[]
            for j in np.flatnonzero(fo==f): p=pred(net,O[j]);P[j]=P[j]+p/NS;R.append(score(p,O[j]))
            log(f"fold {f} seed {s}: com {np.mean([r[0] for r in R]):.3f} inertia {np.mean([r[1] for r in R]):.4f} l1 {np.mean([r[2] for r in R]):.4f} | uniform {U[fo==f].mean(0).round(4)} {time.time()-t0:.0f}s");torch.save(net.state_dict(),f"{OUT}/f{f}_s{s}.pt")
    h=[j for j in range(len(O)) if torch.is_tensor(P[j])];T=np.array([score(P[j],O[j]) for j in h]);log(f"OOF {name} n={len(h)} com {T[:,0].mean():.3f} inertia {T[:,1].mean():.4f} l1 {T[:,2].mean():.4f} | uniform {U[h].mean(0).round(4)} | per fold {[T[fo[h]==f,0].mean().round(3) for f in range(3) if (fo[h]==f).any()]}")
    np.savez(OUT+"/oof.npz",ids=np.array([ids[j] for j in h]),score=T,uniform=U[h],off=np.cumsum([0]+[len(P[j]) for j in h]),p=torch.cat([P[j].half() for j in h]).cpu().numpy())
