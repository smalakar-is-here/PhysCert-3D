"""H200: pre-training of the track E network on PhysXNet part-density grids (geometry only; appearance inputs switched off).
 python pretrain40.py <name> steps=.. key=value     -> runs/<name>/pre.pt
Targets: relative density (0 in empty space), centre of mass, inertia and, for the slot head, the part partition (matched cross-entropy)."""
import sys,os,glob,json,time,math
steps=20000
A=[a for a in sys.argv[2:] if not a.startswith("steps=")]
for a in sys.argv[2:]:
    if a.startswith("steps="): steps=int(a[6:])
sys.argv=[sys.argv[0],sys.argv[1]]+A
import numpy as np,torch,torch.nn.functional as F
import train40 as T
from train40 import C,D,AX,Z,Net,moments,sym
from slots import part_loss
P=np.load("/dev/shm/pc3d_xden/physx.npy",mmap_mode="c");M=json.load(open("physx.json"))     # P: n,64^3 uint8 labels; M: dens, dim, cat
n=len(M["dens"]);cat=np.array(M["cat"]);u,c=np.unique(cat,return_inverse=True);w=1/np.sqrt(np.bincount(c))[c]*np.array(M["ok"]);w/=w.sum()
nd=max(map(len,M["dens"]));DE=torch.zeros(n,nd+2);
for i,d in enumerate(M["dens"]): DE[i,2:2+len(d)]=torch.tensor(d)
LAB=torch.from_numpy(P);DE=DE.to(D);dim=torch.tensor(M["dim"]).to(D)
k1=(torch.arange(Z,device=D)[:,None]-torch.arange(Z,device=D)[None]).float()**2
def edt(m):                                                       # exact squared distance to the nearest True voxel, separable, on the GPU
    x=torch.where(m,0.,1e6)
    for a in (1,2,3):
        x=x.movedim(a,-1);x=torch.stack([(x+k1[j]).amin(-1) for j in range(Z)],-1).movedim(-1,a)
    return x.sqrt()
def make(idx,rs):
    L=LAB[torch.tensor(np.asarray(idx))].to(D).view(-1,Z,Z,Z);S=L>0;dep=edt(~S);e=S&(F.max_pool3d((~S).float()[:,None],3,1,1)[:,0]>0);dn=edt(e);s=S.float()[:,None];f11=F.avg_pool3d(s,11,1,5)[:,0];f21=F.avg_pool3d(s,21,1,10)[:,0];O=[]
    for b,i in enumerate(idx):
        w=S[b].flatten().nonzero()[:,0];x=AX[w];l=L[b].flatten()[w].long();j=torch.exp(torch.randn(nd+2,device=D)*.15);rho=(DE[i]*j)[l]
        if len(w)<60 or rho.sum()<=0: continue
        pitch=float(dim[i])/6000*math.exp(rs.normal()*.2);d=dep[b].flatten()[w];lo,hi=x.amin(0)-.5,x.amax(0)+.5;c=x.mean(0);ne=float(e[b].sum());ext=(hi-lo)*pitch;se=ext.sort(descending=True)[0].clamp_min(1e-4)
        geo=torch.stack([e[b].flatten()[w].float(),d/10,d/d.max(),(d*pitch+1e-4).log()+5,dn[b].flatten()[w]/10,f11[b].flatten()[w],f21[b].flatten()[w]],1)
        q=rho/rho.sum();com,I=moments(q,x)
        desc=torch.stack([*se.log(),torch.tensor(math.log(len(w)*pitch**3),device=D),torch.tensor(math.log(ne*pitch**2),device=D),(len(w)/(hi-lo).clamp_min(1).prod()).log(),(d.max()*pitch).log(),(d.mean()*pitch).log(),(se[2]/se[0]).log(),(se[1]/se[0]).log()])
        O.append(sym(dict(w=w,geo=geo,desc=desc,c=c,rg=((x-c)**2).sum(1).mean().sqrt(),half=(hi-lo)/2,mid=(hi+lo)/2,pitch=pitch,diag=float(ext.norm()),y=(rho/rho.mean()).clamp(0,C["clip"]),com=com,I=I,iou=1.,lab=(l-1).clamp_min(0),pd=(DE[i]*j)[1:]/rho.mean()),int(rs.integers(8))))
    return O
torch.manual_seed(7);rs=np.random.default_rng(7);net=Net().to(D);t0=time.time();os.makedirs(T.OUT,exist_ok=True)
if C["init"]: net.load_state_dict(torch.load(C["init"],weights_only=True))
hold=rs.permutation(n)[:256];w[hold]=0;w/=w.sum()
dec=[p for p in net.parameters() if p.ndim>1];nod=[p for p in net.parameters() if p.ndim<=1];opt=torch.optim.AdamW([{"params":dec,"weight_decay":C["wd"]},{"params":nod,"weight_decay":0}],C["lr"],betas=(.9,.98));sch=torch.optim.lr_scheduler.OneCycleLR(opt,C["lr"],total_steps=steps,pct_start=.05,final_div_factor=50)
ema={k:v.detach().clone() for k,v in net.state_dict().items()};S=np.zeros(4)
def ev():
    own={k:v.clone() for k,v in net.state_dict().items()};net.load_state_dict(ema);net.eval();R=[];r2=np.random.default_rng(1)
    with torch.no_grad():
        for a in range(0,len(hold),8):
            B=[o for o in make(hold[a:a+8],r2)]
            with torch.autocast(D,torch.bfloat16): d,_=net(B,False)
            for p,o in zip(d,B):
                x=AX[o["w"]];c,_=moments(p/p.sum(),x);R.append([float((c-o["com"]).norm()*o["pitch"]/o["diag"]*100),float((x.mean(0)-o["com"]).norm()*o["pitch"]/o["diag"]*100),float((p/p.sum()-o["y"]/o["y"].sum()).abs().sum())])
    net.load_state_dict(own);net.train();return np.mean(R,0).round(4)
for t in range(steps):
    B=make(rs.choice(n,C["bs"],p=w),rs)
    if not B: continue
    with torch.autocast(D,torch.bfloat16): d,Aq=net(B,True)
    L,s=T.loss_fn(d,Aq,B);pl=0.
    if Aq is not None: pl=part_loss(Aq,B);L=L+C["lp"]*pl
    opt.zero_grad(set_to_none=True);L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();sch.step();S+=[*s,float(pl)];k=min(.9995,(1+t)/(10+t))
    with torch.no_grad():
        for x,v in net.state_dict().items(): ema[x].lerp_(v,1-k) if v.is_floating_point() else ema[x].copy_(v)
    if t%500==499: print(t+1,"voxel %.3f com %.2f inertia %.3f part %.3f"%tuple(S/500),round(time.time()-t0),"s",round(torch.cuda.max_memory_allocated()/1e9,1),"GB",flush=True);S[:]=0
    if t%2500==2499: print("HELD-OUT com, uniform com, l1",ev(),flush=True);torch.save(ema,T.OUT+"/pre.pt")
torch.save(ema,T.OUT+"/pre.pt");print("PRE_DONE",flush=True)
