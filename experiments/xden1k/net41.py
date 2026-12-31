"""Track E network, vectorised over the batch (same model and losses as train40/slots; checked against them by test41.py).
A batch is 'ragged': all solid voxels of all objects in one list with an object index bi, so the CPU issues a fixed number of operations per step."""
import ctypes,os,sys,json,time,math
try: _l=ctypes.CDLL("libcuda.so.1");_l.cuInit(0);_l.cuDevicePrimaryCtxSetFlags_v2(0,4)     # wait for the GPU without spinning (the account has half a CPU core)
except Exception as e: print("blocking sync not set",e)
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.checkpoint import checkpoint
D="cuda";Z=64;V=Z**3;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=True
C=dict(arch="u32",head="slot",ep=60,bs=8,lr=1e-3,wd=.05,ch=32,lc=20.,li=3.,seeds=1,seed0=0,K=16,drop=.1,cdrop=.1,vomp=1,lift=1,glob=1,photo=1,init="",folds="012",ema=.999,aug=1,lp=.5,clip=8.,co=0,ck=1,srf=0,sdrop=.1,d28=0,vl=0,vdrop=.15,steps=20000)
AX=torch.stack(torch.meshgrid(*[torch.arange(Z)+.5]*3,indexing="ij"),-1).reshape(-1,3).to(D)
def _sy(k):
    M=torch.eye(3)
    if k&4: M=torch.diag(torch.tensor([-1.,1,1]))@M
    for _ in range(k&3): M=torch.tensor([[0.,0,1],[0,1,0],[-1,0,0]])@M
    return M
SY=torch.stack([_sy(k) for k in range(8)]).to(D)                  # symmetries that keep the vertical axis
def config(argv):
    for a in argv: k,v=a.split("=");C[k]=type(C[k])(v)
def seg(v,b,n): return torch.zeros((n,)+v.shape[1:],device=v.device,dtype=v.dtype).index_add_(0,b,v)
def turn(o,ks):
    """apply symmetry ks[b] to every object of the batch (voxel index and targets)"""
    M=SY[torch.tensor(np.asarray(ks),device=D)];Mb=M[o["bi"]];f=lambda p:torch.einsum("bij,bj->bi",M,p-32)+32
    x=torch.einsum("nij,nj->ni",Mb,AX[o["w"]]-32)+32;i=(x-.5).round().long();o["w"]=(i[:,0]*Z+i[:,1])*Z+i[:,2];o["c"]=f(o["c"]);o["mid"]=f(o["mid"]);o["half"]=torch.einsum("bij,bj->bi",M.abs(),o["half"])
    if "srf" in o: a=o["srf"].float().clone();a[:,8:11]=torch.einsum("nij,nj->ni",Mb,a[:,8:11]);o["srf"]=a
    if "com" in o: o["com"]=f(o["com"]);o["I"]=M@o["I"]@M.transpose(1,2)
    return o
def merge(a,b):
    """join two batches; b may lack the appearance inputs"""
    o={};na,nb=a["B"],b["B"]
    for k in a:
        if k=="B": continue
        x=a[k];y=b.get(k)
        if k=="bi": y=y+na
        if k=="lrow": o[k]=torch.cat([x,torch.zeros(len(b["bi"]),dtype=x.dtype,device=D)]);continue
        if k=="lift": o[k]=x;continue
        if y is None: y=torch.zeros((nb if len(x)==na else len(b["bi"]),)+x.shape[1:],device=D,dtype=x.dtype)
        if k=="pd" and x.shape[1]!=y.shape[1]: m=max(x.shape[1],y.shape[1]);x=F.pad(x,(0,m-x.shape[1]));y=F.pad(y,(0,m-y.shape[1]))
        o[k]=torch.cat([x,y.to(x.dtype)])
    o["B"]=na+nb;return o
# ---- network (parameter names as in train40)
class GN(nn.GroupNorm):
    def forward(s,x):
        with torch.autocast(D,enabled=False): return F.group_norm(x,s.num_groups,s.weight.to(x.dtype),s.bias.to(x.dtype),s.eps)
class RB(nn.Module):
    def __init__(s,a,b,g,p=0.):
        super().__init__();s.n1=GN(8,a);s.c1=nn.Conv3d(a,b,3,padding=1);s.n2=GN(8,b);s.c2=nn.Conv3d(b,b,3,padding=1);s.f=nn.Linear(g,2*b);s.k=nn.Conv3d(a,b,1) if a!=b else nn.Identity();s.p=nn.Dropout3d(p);nn.init.zeros_(s.c2.weight);nn.init.zeros_(s.c2.bias);nn.init.zeros_(s.f.weight);nn.init.zeros_(s.f.bias)
    def forward(s,x,g):
        h=s.c1(F.silu(s.n1(x)));a,b=s.f(g)[:,:,None,None,None].chunk(2,1);return s.k(x)+s.c2(s.p(F.silu(s.n2(h)*(1+a)+b)))
class Att(nn.Module):
    def __init__(s,c,h=6,p=0.):super().__init__();s.n=nn.LayerNorm(c);s.a=nn.MultiheadAttention(c,h,dropout=p,batch_first=True);s.m=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,3*c),nn.GELU(),nn.Dropout(p),nn.Linear(3*c,c))
    def forward(s,x):q=s.n(x);x=x+s.a(q,q,q,need_weights=False)[0];return x+s.m(x)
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
    def forward(s,o,tr):
        n,bi=o["B"],o["bi"];x=AX[o["w"]];gi=bi*V+o["w"];u=(x-o["mid"][bi])/o["half"][bi];f=s.sg(torch.cat([o["geo"].float(),u,u.abs(),(x-o["c"][bi])/o["rg"][bi,None]],1))
        kp=lambda on:o["has"]*on*((torch.rand(n,device=D)>=C["cdrop"]).float() if tr else 1.)        # whole-object input dropout
        for on,mod,key in ((C["vomp"],s.sm,"mat"),(C["vomp"],s.sh,"hid"),(C["lift"],s.sl,"lift")):
            if on and key in o: k=kp(1)[bi,None];v=(o["lift"][o["lrow"]] if key=="lift" else o[key]).float();f=f+mod(torch.cat([v*k,k],1))
            else: f=f+mod.bias
        X=torch.zeros(n*V,C["ch"],device=D,dtype=torch.bfloat16);X=X.index_copy(0,gi,f.to(X.dtype));g=s.g2(o["desc"])
        if C["glob"] and "glob" in o: k=kp(1)[:,None];ph=torch.cat([torch.ones(1152,device=D),torch.full((1152,),float(C["photo"]),device=D)]);g=g+k*s.g1(o["glob"]*ph*24)+(1-k)*s.miss
        else: g=g+s.miss
        g=s.gm(g);x=X.view(n,V,-1).transpose(1,2).reshape(n,-1,Z,Z,Z);S=[];ck=tr and C["ck"]
        for i,l in enumerate(s.d):
            for r in l: x=checkpoint(r,x,g,use_reentrant=False) if ck and i<1 else r(x,g)
            if i<3: S.append(x);x=F.avg_pool3d(x,2)
        h=x.flatten(2).transpose(1,2)+s.pos
        for a in s.att: h=a(h)
        x=h.transpose(1,2).reshape(x.shape)
        for i,l in enumerate(s.u):
            x=F.interpolate(x,scale_factor=2,mode="nearest");x=torch.cat([x,S.pop()],1)
            for r in l: x=checkpoint(r,x,g,use_reentrant=False) if ck and i==2 else r(x,g)
        x=s.o(x)
        if C["head"]=="plain": return F.softplus(s.h(x).flatten()[gi].float())+.02,None
        q=s.q.expand(n,-1,-1);m=s.kn(h)
        for c,a in zip(s.ca,s.sa): q=q+c(q,m,m,need_weights=False)[0];q=a(q)
        E=s.me(q).float();R=(s.re(q)[...,0].float()).clamp(-5,3).exp();v=s.vo(x).flatten(2).float();ar=s.air(x).flatten().float()[gi]
        with torch.autocast(D,enabled=False): l=torch.cat([ar[:,None],(E@v/math.sqrt(E.shape[-1])).transpose(1,2).reshape(n*V,-1)[gi]],1);a=l.softmax(1);return (a[:,1:]*R[bi]).sum(1)+.005,(l,R)
class Net32(nn.Module):
    """Convolutions at 32^3 and below, attention at 8^3, point decoder on the solid voxels of the 64^3 grid (skip from the voxel features)."""
    def __init__(s):
        super().__init__();c=C["ch"];w=[2*c,4*c,6*c];g=128;p=C["drop"];s.nG,s.nM,s.nH,s.nL=7,4,64,64
        s.sg=nn.Linear(s.nG+9,c);s.sm=nn.Linear(s.nM+1,c);s.sh=nn.Linear(s.nH+1,c);s.sl=nn.Linear(s.nL+1,c);s.pt=nn.Sequential(nn.SiLU(),nn.Linear(c,2*c),nn.SiLU(),nn.Linear(2*c,c))
        s.g1=nn.Sequential(nn.Linear(2304,g),nn.Dropout(.3));s.g2=nn.Linear(10,g);s.gm=nn.Sequential(nn.SiLU(),nn.Linear(g,g),nn.SiLU());s.miss=nn.Parameter(torch.zeros(g))
        if C["vl"]: s.sv=nn.Linear(3,c);nn.init.zeros_(s.sv.weight);nn.init.zeros_(s.sv.bias)      # region answers of the vision-language model (X5)
        if C["srf"]: s.sr=nn.Linear(13,c)                                 # track S: all mesh surfaces (PRISM's 'surf' grid), also hidden ones
        if C["d28"]: s.g3=nn.Linear(28,g);nn.init.zeros_(s.g3.weight);nn.init.zeros_(s.g3.bias)      # track S: PRISM's 28 whole-mesh descriptors, standardised on development objects
        s.inp=nn.Conv3d(8*c,w[0],1);s.d=nn.ModuleList();s.u=nn.ModuleList();a=w[0]
        for b in w: s.d.append(nn.ModuleList([RB(a,b,g,p),RB(b,b,g,p)]));a=b
        s.pos=nn.Parameter(torch.randn(1,512,w[2])*.02);s.att=nn.ModuleList(Att(w[2],6,p) for _ in range(4))
        for i in (1,0): s.u.append(nn.ModuleList([RB(w[i+1]+w[i],w[i],g,p),RB(w[i],w[i],g,p)]))
        s.o=nn.Sequential(GN(8,w[0]),nn.SiLU(),nn.Conv3d(w[0],8*c,1));s.dec=nn.Sequential(nn.LayerNorm(2*c),nn.Linear(2*c,4*c),nn.SiLU(),nn.Linear(4*c,2*c),nn.SiLU())
        if C["head"]=="plain": s.h=nn.Linear(2*c,1);nn.init.zeros_(s.h.weight);nn.init.constant_(s.h.bias,.55)
        else:
            t=w[2];K=C["K"];s.q=nn.Parameter(torch.randn(1,K,t)*.5);s.ca=nn.ModuleList(nn.MultiheadAttention(t,6,dropout=p,batch_first=True) for _ in range(3));s.sa=nn.ModuleList(Att(t,6,p) for _ in range(3));s.kn=nn.LayerNorm(t);s.me=nn.Sequential(nn.LayerNorm(t),nn.Linear(t,t),nn.GELU(),nn.Linear(t,2*c));s.re=nn.Sequential(nn.LayerNorm(t),nn.Linear(t,1));s.vo=nn.Linear(2*c,2*c);s.air=nn.Linear(2*c,1);nn.init.zeros_(s.re[1].weight);nn.init.constant_(s.re[1].bias,0.);nn.init.zeros_(s.air.weight);nn.init.constant_(s.air.bias,-3.)
        s.ix=None
    def forward(s,o,tr):
        n,bi,c=o["B"],o["bi"],C["ch"];x=AX[o["w"]];u=(x-o["mid"][bi])/o["half"][bi];f=s.sg(torch.cat([o["geo"].float(),u,u.abs(),(x-o["c"][bi])/o["rg"][bi,None]],1));W=o["w"];i,j,k=W//4096,(W//64)%64,W%64;cell=bi*32768+((i//2)*32+j//2)*32+k//2;sub=(i%2)*4+(j%2)*2+k%2;gi=cell*8+sub
        kp=lambda:o["has"]*((torch.rand(n,device=D)>=C["cdrop"]).float() if tr else 1.)
        for on,mod,key in ((C["vomp"],s.sm,"mat"),(C["vomp"],s.sh,"hid"),(C["lift"],s.sl,"lift")):
            if on and key in o: z=kp()[bi,None];v=(o["lift"][o["lrow"]] if key=="lift" else o[key]).float();f=f+mod(torch.cat([v*z,z],1))
            else: f=f+mod.bias
        if C["vl"] and "vl" in o: f=f+s.sv(o["vl"].float())*((torch.rand(n,device=D)>=C["vdrop"]).float()[bi,None] if tr else 1.)
        if C["srf"]: f=f+s.sr(o["srf"].float())*((torch.rand(n,device=D)>=C["sdrop"]).float()[bi,None] if tr else 1.)      # hidden surfaces switched off for some objects: the same weights serve track E
        f=f+s.pt(f);X=torch.zeros(n*V,c,device=D,dtype=torch.bfloat16).index_copy(0,gi,f.to(torch.bfloat16));g=s.g2(o["desc"])
        if C["glob"] and "glob" in o: z=kp()[:,None];ph=torch.cat([torch.ones(1152,device=D),torch.full((1152,),float(C["photo"]),device=D)]);g=g+z*s.g1(o["glob"]*ph*24)+(1-z)*s.miss
        else: g=g+s.miss
        if C["d28"] and "d28" in o: g=g+s.g3(o["d28"])*kp()[:,None]
        g=s.gm(g);x=s.inp(X.view(n,32768,8*c).transpose(1,2).reshape(n,8*c,32,32,32));S=[]
        for a,l in enumerate(s.d):
            for r in l: x=r(x,g)
            if a<2: S.append(x);x=F.avg_pool3d(x,2)
        h=x.flatten(2).transpose(1,2)+s.pos
        for a in s.att: h=a(h)
        x=h.transpose(1,2).reshape(x.shape)
        for l in s.u:
            x=torch.cat([F.interpolate(x,scale_factor=2,mode="nearest"),S.pop()],1)
            for r in l: x=r(x,g)
        y=s.dec(torch.cat([s.o(x).flatten(2).transpose(1,2).reshape(n*V,c)[gi],f],1))
        if C["head"]=="plain": return F.softplus(s.h(y)[:,0].float())+.02,None
        q=s.q.expand(n,-1,-1);m=s.kn(h)
        for c_,a in zip(s.ca,s.sa): q=q+c_(q,m,m,need_weights=False)[0];q=a(q)
        E=s.me(q).float();R=(s.re(q)[...,0].float()).clamp(-5,3).exp();v=s.vo(y).float();ar=s.air(y).float();N=torch.bincount(bi,minlength=n).tolist()
        with torch.autocast(D,enabled=False): l=torch.cat([ar,torch.cat([a@e.T for a,e in zip(v.split(N),E)])/math.sqrt(E.shape[-1])],1);a=l.softmax(1);return (a[:,1:]*R[bi]).sum(1)+.005,(l,R)
def build(): return (Net32 if C["arch"]=="u32" else Net)().to(D)
# ---- physics and losses
def moments(q,x,bi,n):
    c=seg(q[:,None]*x,bi,n);r=x-c[bi];return c,torch.eye(3,device=D,dtype=q.dtype)[None]*seg(q*(r**2).sum(1),bi,n)[:,None,None]-seg(q[:,None,None]*r[:,:,None]*r[:,None],bi,n)
def physics_loss(p,o):
    bi,n=o["bi"],o["B"];N=seg(torch.ones_like(p),bi,n);S=seg(p,bi,n);r=p/(S/N)[bi];q=p/S[bi];c,I=moments(q,AX[o["w"]],bi,n);e=r-o["y"];v=seg(e.abs()+e**2,bi,n)/N
    lc=(c-o["com"]).norm(dim=1)*o["pitch"]/o["diag"];li=(I-o["I"]).flatten(1).norm(dim=1)/o["I"].flatten(1).norm(dim=1);return (o["iou"]*(v+C["lc"]*lc+C["li"]*li)).mean(),torch.stack([v.mean(),lc.mean()*100,li.mean()]).detach()
def part_loss(A,o,wr=.3):
    """slot 0 is empty space, slots 1..K are matched one-to-one to the true parts (Hungarian); cross-entropy + Dice + log-density of matched slots"""
    l,R=A;bi,n,y=o["bi"],o["B"],o["lab"];K=R.shape[1];P=o["pd"].shape[1];lg=l.log_softmax(1);a=lg.exp();key=bi*P+y;cn=seg(torch.ones_like(l[:,0]),key,n*P).view(n,P);HA=seg(a[:,1:],key,n*P).view(n,P,K);sa=HA.sum(1)
    with torch.no_grad(): HL=seg(lg[:,1:],key,n*P).view(n,P,K);co=-HL/cn.clamp_min(1)[...,None]+2*(1-2*HA/(cn[...,None]+sa[:,None]+1));co,c0=co.float().cpu().numpy(),cn.cpu().numpy()
    T=np.full((n,P),-1);T[:,0]=0;Q=[]
    for b in range(n):
        u=np.flatnonzero(c0[b,1:]>0)+1
        if len(u)>K: u=u[np.argsort(-c0[b,u])[:K]]
        if len(u):
            i,j=linear_sum_assignment(co[b][u]);T[b,u[i]]=j+1;Q+=[(b,p,k,1/len(u)) for p,k in zip(u[i],j)]
    T=torch.tensor(T,device=D);t=T.view(-1)[key];w=(t>=0).float()/cn.view(-1)[key].clamp_min(1).sqrt();hl=o["hl"];L=-(seg(w*lg.gather(1,t.clamp_min(0)[:,None])[:,0],bi,n)/seg(w,bi,n).clamp_min(1e-6))
    if Q:
        q=np.array(Q);b,p,k=(torch.tensor(q[:,i],device=D).long() for i in range(3));z=torch.tensor(q[:,3],device=D).float();d=1-2*HA[b,p,k]/(cn[b,p]+sa[b,k]+1)+wr*F.smooth_l1_loss((R[b,k]+1e-3).log(),(o["pd"][b,p]+1e-3).log().clamp(-5,3),reduction="none");L=L+seg(d*z,b,n)
    return (L*hl).sum()/hl.sum().clamp_min(1)
def loss_all(net,o):
    with torch.autocast(D,torch.bfloat16): p,A=net(o,True)
    L,s=physics_loss(p.float(),o);pl=torch.zeros((),device=D)
    if A is not None and C["lp"]: pl=part_loss(A,o);L=L+C["lp"]*pl
    return L,torch.cat([s,pl.detach()[None]])
class Trainer:
    def __init__(s,net,steps,warm):
        s.net=net;s.P=list(net.parameters());dec=[p for p in s.P if p.ndim>1];nod=[p for p in s.P if p.ndim<=1];s.opt=torch.optim.AdamW([{"params":dec,"weight_decay":C["wd"]},{"params":nod,"weight_decay":0}],C["lr"],betas=(.9,.98),foreach=True)
        s.sch=torch.optim.lr_scheduler.OneCycleLR(s.opt,C["lr"],total_steps=steps,pct_start=warm,final_div_factor=100);s.E=[p.detach().clone() for p in s.P];s.t=0
    def step(s,o,cap=.999):
        L,st=loss_all(s.net,o);s.opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(s.P,5.,foreach=True);s.opt.step();s.sch.step();s.t+=1;torch._foreach_lerp_(s.E,[p.detach() for p in s.P],1-min(cap,s.t/(9+s.t)));return st
    def ema(s): return {k:e.clone() for (k,_),e in zip(s.net.named_parameters(),s.E)}
# ---- PhysXNet batches (geometry only), built on the GPU from 64^3 part labels
class PhysX:
    def __init__(s,seed=7):
        s.L=torch.from_numpy(np.load("/dev/shm/pc3d_xden/physx.npy",mmap_mode="c"));M=json.load(open("physx.json"));s.n=n=len(M["dens"]);_,c=np.unique(np.array(M["cat"]),return_inverse=True);w=1/np.sqrt(np.bincount(c))[c]*np.array(M["ok"])
        nd=max(map(len,M["dens"]));T=torch.zeros(n,nd+2)
        for i,d in enumerate(M["dens"]): T[i,2:2+len(d)]=torch.tensor(d)
        s.T=T.to(D);s.dim=torch.tensor(M["dim"],dtype=torch.float32,device=D);s.hold=np.random.default_rng(seed).permutation(n)[:256];w[s.hold]=0;s.w=np.cumsum(w/w.sum());s.k=(torch.arange(Z,device=D)[:,None]-torch.arange(Z,device=D)[None]).float()**2
    def pick(s,rs,m): return np.searchsorted(s.w,rs.random(m)*s.w[-1]).clip(0,s.n-1)
    def edt(s,m):
        x=torch.where(m,0.,1e6)
        for a in (1,2,3): x=torch.cat([(c.movedim(a,-1).unsqueeze(-2)+s.k).amin(-1).movedim(-1,a) for c in x.split(4)])
        return x.sqrt()
    def hints(s,x,bi,n,N,ext,l,T,m=640):
        """simulated answers of the vision-language model (X7): log density of the part seen at the nearest exterior point, wrong or noisy for some parts; half of the objects use six coarse regions instead of true parts"""
        r=torch.rand(len(bi),device=D)+(~ext)*10+bi*100;order=r.argsort();st=torch.cumsum(N,0)-N;ne=seg(ext.float(),bi,n).clamp_min(1);pk=(torch.rand(n,m,device=D)*ne[:,None]).long();P=order[(st[:,None]+pk).long().clamp_max(len(bi)-1)]          # m random exterior voxels per object
        p=x[P];g=l[P];G=T.shape[1];ld=T.clamp(.02,12).log();no=torch.randn(ld.shape,device=D)*.3;wr=torch.rand(ld.shape,device=D)<.1;ld=torch.where(wr,torch.rand(ld.shape,device=D)*4.4-2.3,ld+no);h=ld.gather(1,g)
        c=p[:,:6]+torch.randn(n,6,3,device=D);k=torch.cdist(p,c).argmin(2);on=F.one_hot(k,6).float();hr=(on.transpose(1,2)@h[...,None])[...,0]/on.sum(1).clamp_min(1);h=torch.where(torch.rand(n,1,device=D)<.5,h,hr.gather(1,k))
        o=torch.cat([(((x[a:a+32768,None]-p[bi[a:a+32768]])**2).sum(-1)).argmin(1) for a in range(0,len(bi),32768)]);v=h[bi,o];return torch.stack([v-(seg(v,bi,n)/N)[bi],(v-.5)/1.5,torch.ones_like(v)],1)
    def batch(s,idx,rs,ks=None):
        n=len(idx);ii=torch.tensor(np.asarray(idx));L=s.L[ii].to(D);ii=ii.to(D);S=(L>0).view(n,Z,Z,Z);gi=S.flatten().nonzero()[:,0];bi=gi//V;w=gi%V;x=AX[w];l=L.flatten()[gi].long();N=seg(torch.ones_like(x[:,0]),bi,n)
        out=~S;e=S&(F.max_pool3d(out.float()[:,None],3,1,1)[:,0]>0);dep=s.edt(out).flatten()[gi];dn=s.edt(e).flatten()[gi];bx=S.float()[:,None]
        box=lambda k:F.avg_pool3d(F.avg_pool3d(F.avg_pool3d(bx,(k,1,1),1,(k//2,0,0)),(1,k,1),1,(0,k//2,0)),(1,1,k),1,(0,0,k//2)).flatten()[gi]
        T=s.T[ii]*torch.exp(torch.randn(s.T[ii].shape,device=D)*.15);rho=T[bi,l];rm=seg(rho,bi,n)/N;b3=bi[:,None].expand(-1,3);lo=torch.full((n,3),1e3,device=D).scatter_reduce(0,b3,x,"amin")-.5;hi=torch.full((n,3),-1e3,device=D).scatter_reduce(0,b3,x,"amax")+.5
        pt=s.dim[ii]/6000*torch.tensor(np.exp(rs.normal(size=n)*.2),device=D).float();c=seg(x,bi,n)/N[:,None];rg=(seg(((x-c[bi])**2).sum(1),bi,n)/N).sqrt();ext=(hi-lo)*pt[:,None];se=ext.sort(1,descending=True)[0].clamp_min(1e-4);dm=torch.zeros(n,device=D).scatter_reduce(0,bi,dep,"amax");es=e.flatten()[gi].float();ne=seg(es,bi,n)
        srf=None
        if C["srf"]:                                               # surfaces of all parts: outer surface and boundaries between part labels
            Q=L.view(n,Z,Z,Z);b=e.clone()
            for ax in (1,2,3): u,v=Q.narrow(ax,0,Z-1),Q.narrow(ax,1,Z-1);b.narrow(ax,0,Z-1).logical_or_((u!=v)&(u>0)&(v>0))
            G=s.T.shape[1];key=bi*G+l;Nl=seg(torch.ones_like(dep),key,n*G).clamp_min(1);fr=Nl/N.repeat_interleave(G);cl=seg(x,key,n*G)/Nl[:,None];mn=torch.full((n*G,),1e9,device=D).scatter_reduce(0,key,dep,"amin");db=s.edt(b).flatten()[gi];nc=((fr>.01)&(seg(torch.ones_like(dep),key,n*G)>0)).view(n,G).sum(1).float()
            C0=seg(x,bi,n)/N[:,None];r0=(seg(((x-C0[bi])**2).sum(1),bi,n)/N).sqrt();d0=torch.zeros(n,device=D).scatter_reduce(0,bi,dep,"amax");p0=pt[bi]
            srf=torch.cat([torch.stack([b.flatten()[gi].float(),db/10,db/dep.clamp_min(1),fr[key],(Nl[key]*p0**3).log()/5,(seg(dep,key,n*G)/Nl)[key]/d0[bi],(seg(e.flatten()[gi].float(),key,n*G)/Nl)[key],(mn[key]>1.8).float()],1),(cl[key]-C0[bi])/r0[bi,None],torch.stack([nc.log()[bi],fr[key]*(fr[key]+1e-9).log()],1)],1)      # same 13 channels as cells.py; the cells are the part labels
        geo=torch.stack([es,dep/10,dep/dm[bi],(dep*pt[bi]+1e-4).log()+5,dn/10,box(11),box(21)],1);desc=torch.cat([se.log(),torch.stack([(N*pt**3).log(),(ne*pt**2).log(),(N/(hi-lo).clamp_min(1).prod(1)).log(),(dm*pt).log(),(seg(dep,bi,n)/N*pt).log(),(se[:,2]/se[:,0]).log(),(se[:,1]/se[:,0]).log()],1)],1)
        q=rho/(rm*N)[bi];com,I=moments(q,x,bi,n);o=dict(B=n,bi=bi,w=w,geo=geo,desc=desc,c=c,rg=rg,half=(hi-lo)/2,mid=(hi+lo)/2,pitch=pt,diag=ext.norm(dim=1),y=(rho/rm[bi]).clamp(0,C["clip"]),com=com,I=I,iou=torch.ones(n,device=D),lab=(l-1).clamp_min(0),pd=T[:,1:]/rm[:,None],hl=torch.ones(n,device=D),has=torch.zeros(n,device=D))
        if srf is not None: o["srf"]=srf
        if C["vl"]: o["vl"]=s.hints(x,bi,n,N,e.flatten()[gi],l,T)
        return turn(o,ks if ks is not None else rs.integers(8,size=n) if C["aug"] else np.zeros(n,int))
