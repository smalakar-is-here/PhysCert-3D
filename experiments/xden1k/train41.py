"""H200, track E: fine-tuning on XDen-1K (vectorised version of train40).
 python train41.py <name> key=value ...           three-fold out-of-fold on the development folds -> runs/<name>/oof.npz
 python train41.py <name> final=1 key=value ...   train on all development objects, predict folds 3-4 (no label of them exists here) -> runs/<name>/final.npz
co=<m> adds m PhysXNet objects to every batch."""
import sys;from net41 import *;from scipy import ndimage;from cells import cell_features
C.update(final=0,lrp=1.,off0=0.);name=sys.argv[1];config(sys.argv[2:]);torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".97")))
FO=json.load(open("object_folds.json"))["folds"]["xden"];OUT=f"runs/{name}";os.makedirs(OUT,exist_ok=True);t0=time.time();R0="/dev/shm/pc3d_xden/"
def log(x): print(x,flush=True);open(OUT+"/log.txt","a").write(x+"\n")
def answers(i,e,w):
    """region densities of the vision-language model (X7) at the nearest exterior voxel"""
    with np.load(f"ask/{i}.npz") as z:a,d=z["a"].astype(int),z["d"].astype(np.float64);assert (z["e"]==e).all()
    d=np.where(np.isnan(d),np.nanmean(d) if np.isfinite(d).any() else 1.,d);m=np.ones(V,bool);m[e]=False;_,ix=ndimage.distance_transform_edt(m.reshape(Z,Z,Z),return_indices=True);row=np.zeros(V,int);row[e]=np.arange(len(e));v=np.log(d.clip(.02,12))[a[row[np.ravel_multi_index(ix,(Z,)*3).ravel()[w]]]];return np.c_[v-v.mean(),(v-.5)/1.5,np.ones(len(w))].astype(np.float16)
def load(i,ref):
    with np.load(f"obj/{i}/grid.npz") as z:pitch=float(z["pitch"]);ext=z["extents"].copy();org=z["origin"].copy();sf=z["surf"].ravel().copy()
    with np.load(f"f40/{i}.npz") as z:f={k:z[k] for k in z.files}
    w=f["w"];s=np.zeros(V,bool);s[w]=True;S=s.reshape(Z,Z,Z);d=ndimage.distance_transform_edt(S).ravel()[w];e=np.zeros(V,bool);e[f["e"]]=True;q=np.zeros(V,bool);q[f["e"][f["nvis"]>0]]=True;dn,ix=ndimage.distance_transform_edt(~q.reshape(Z,Z,Z),return_indices=True);row=np.zeros(V,np.int32);row[f["e"]]=np.arange(len(f["e"]))
    x=np.stack(np.unravel_index(w,(Z,)*3),1)+.5;lo,hi=x.min(0)-.5,x.max(0)+.5;c=x.mean(0);vm=f["vomp"].astype(np.float32);bx=lambda k:ndimage.uniform_filter(S.astype(np.float32),k,mode="constant").ravel()[w];se=np.sort(ext)[::-1]
    o=dict(w=w.astype(np.int32),geo=np.c_[e[w],d/10,d/d.max(),np.log(d*pitch+1e-4)+5,dn.ravel()[w]/10,bx(11),bx(21)].astype(np.float16),mat=np.c_[vm[:,0]-vm[:,0].mean(),vm[:,0]-3,(vm[:,1]-9)/2,(vm[:,2]-.35)*10].astype(np.float16),hid=np.c_[f["hid"],f["vol"]].astype(np.float16),lift=f["lift"].astype(np.float16),lrow=row[np.ravel_multi_index(ix,(Z,)*3).ravel()[w]],
        glob=np.r_[f["glob"],f["photo"]].astype(np.float32),desc=np.array([*np.log(se),np.log(len(w)*pitch**3),np.log(e.sum()*pitch**2),np.log(len(w)/np.prod((ext/pitch).clip(1))),np.log(d.max()*pitch),np.log(d.mean()*pitch),np.log(se[2]/se[0]),np.log(se[1]/se[0])],np.float32),c=c,rg=np.sqrt(((x-c)**2).sum(1).mean()),half=(hi-lo)/2,mid=(hi+lo)/2,pitch=pitch,diag=np.linalg.norm(ext),has=1.)
    if C["d28"]:
        with np.load(f"obj/{i}/descriptors.npz") as z:o["d28"]=((z["values"]-DM[0])/DM[1]).astype(np.float32)
    if C["vl"]: o["vl"]=answers(i,f["e"],w)
    if C["srf"]: o["srf"]=cell_features(S,sf.reshape(Z,Z,Z).astype(bool),pitch).astype(np.float16)
    if ref:
        with np.load(f"ref/{i}.npz") as z:r={k:z[k] for k in z.files}
        rho=r["rho"].astype(np.float64).ravel()[w];o.update(y=np.clip(rho/rho.mean(),0,C["clip"]).astype(np.float32),yraw=(rho/rho.sum()).astype(np.float32),com=(r["com"]-org)/pitch,I=r["inertia"]/float(r["mass_kg"])/pitch**2,iou=float(r["iou"]),hl=0.,lab=np.zeros(len(w),np.uint8),pd=np.zeros(24,np.float32))
        if os.path.exists(f"parts/{i}.npz"):
            with np.load(f"parts/{i}.npz") as z:o["lab"]=z["lab"].ravel()[w].astype(np.uint8);o["pd"][1:1+len(z["dens"])]=z["dens"]*1000/rho.mean();o["hl"]=1.
    return o
DV=[i for i in sorted(FO,key=int) if FO[i]<3];DM=np.stack([np.load(f"obj/{i}/descriptors.npz")["values"] for i in DV]) if C["d28"] else None;DM=(DM.mean(0),DM.std(0)+1e-6) if C["d28"] else None     # development objects only
VOX=("w","vl","srf","geo","mat","hid","lrow","y","yraw","lab")
class Data:
    """all objects on the GPU; voxel arrays concatenated, batches cut out by ranges"""
    def __init__(s,ids,ref,cf):
        if os.path.exists(cf) and (c:=torch.load(cf,weights_only=False))["ids"]==ids: A,s.n,s.m=c["A"],c["n"],c["m"]
        else:
            O=[load(i,ref) for i in ids];s.n=[len(o["w"]) for o in O];s.m=[len(o["lift"]) for o in O];A={k:torch.from_numpy(np.concatenate([o[k] for o in O]) if k in VOX+("lift",) else np.stack([np.asarray(o[k],np.float32) for o in O])) for k in O[0]};torch.save(dict(ids=ids,A=A,n=s.n,m=s.m),cf)
        s.ids=ids;s.A={k:v.to(D) for k,v in A.items()};s.o=np.r_[0,np.cumsum(s.n)];s.q=np.r_[0,np.cumsum(s.m)]
    def batch(s,idx,ks):
        B=len(idx);n=[s.n[i] for i in idx];g=torch.tensor(np.asarray(idx),device=D);o=dict(B=B,bi=torch.repeat_interleave(torch.arange(B,device=D),torch.tensor(n,device=D),output_size=sum(n)))
        for k,v in s.A.items(): o[k]=torch.cat([v[s.o[i]:s.o[i+1]] for i in idx]) if k in VOX else torch.cat([v[s.q[i]:s.q[i+1]] for i in idx]) if k=="lift" else v[g]
        o["w"]=o["w"].long();o["lrow"]=o["lrow"].long()+torch.tensor(np.r_[0,np.cumsum([s.m[i] for i in idx])[:-1]],device=D)[o["bi"]]
        if "lab" in o: o["lab"]=o["lab"].long()
        return turn(o,ks)
def scores(p,o):
    """PRISM definitions of com_pct, inertia_log, l1 (double precision)"""
    bi,n=o["bi"],o["B"];p=p.double();q=p/seg(p,bi,n)[bi];c,I=moments(q,AX[o["w"]].double(),bi,n);a=torch.linalg.eigvalsh(I);b=torch.linalg.eigvalsh(o["I"].double());return torch.stack([(c-o["com"]).norm(dim=1)*o["pitch"]/o["diag"]*100,(a/b).log().abs().mean(1),seg((q-o["yraw"]).abs(),bi,n)],1)
def fit(X,tr,seed,PX):
    torch.manual_seed(seed);rs=np.random.default_rng(seed);net=build()
    if C["init"]: own=net.state_dict();ok={k:v for k,v in torch.load(C["init"],weights_only=True).items() if k in own and own[k].shape==v.shape};net.load_state_dict(ok,strict=False);log(f"init {len(ok)}/{len(own)}")
    n=math.ceil(len(tr)/C["bs"]);T=Trainer(net,n*C["ep"],.15);tr=np.array(tr)
    for e in range(C["ep"]):
        net.train();P=rs.permutation(tr);S=0
        for a in range(0,len(P),C["bs"]):
            i=P[a:a+C["bs"]];o=X.batch(i,rs.integers(8,size=len(i)) if C["aug"] else np.zeros(len(i),int))
            if C["co"]: o.pop("yraw");o=merge(o,PX.batch(PX.pick(rs,C["co"]),rs))
            S=S+T.step(o,C["ema"])
        if e%10==9 or e==0: s=(S/n).tolist();log(f"  ep {e+1} voxel {s[0]:.3f} com {s[1]:.2f}% inertia {s[2]:.3f} part {s[3]:.3f} {time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
    with torch.no_grad(): torch._foreach_copy_(T.P,T.E)
    return net.eval()
@torch.no_grad()
def pred(net,X,j):
    o=X.batch([j]*8,np.arange(8))
    with torch.autocast(D,torch.bfloat16): p,_=net(o,False)
    p=p.float().view(8,-1);return (p/p.mean(1,keepdim=True)).mean(0)
if __name__=="__main__":
    ids=sorted((i for i in FO if FO[i]<3 and os.path.exists(f"f40/{i}.npz") and os.path.exists(f"ref/{i}.npz")),key=int);log(json.dumps(C)+f" n={len(ids)}");X=Data(ids,True,R0+(("devS28.pt" if C["d28"] else "devS.pt") if C["srf"] else "dev41.pt").replace(".pt","_vl.pt" if C["vl"] else ".pt"));fo=np.array([FO[i] for i in ids]);NS=C["seeds"];PX=PhysX() if C["co"] else None;log(f"loaded {time.time()-t0:.0f}s {torch.cuda.memory_allocated()/1e9:.1f}GB");SD=range(C["seed0"],C["seed0"]+NS)
    one=lambda j:X.batch([j],[0]);sc=lambda p,j:scores(p,one(j))[0].cpu().numpy()
    if C["final"]:
        cid=sorted((i for i in FO if FO[i]>=3),key=int);Y=Data(cid,False,R0+(("confS28.pt" if C["d28"] else "confS.pt") if C["srf"] else "conf41.pt").replace(".pt","_vl.pt" if C["vl"] else ".pt"));P=[0]*len(cid)
        for s in SD:
            net=fit(X,range(len(ids)),100*s+9,PX);P=[p+pred(net,Y,j)/NS for j,p in enumerate(P)];torch.save(net.state_dict(),f"{OUT}/final_s{s}.pt")
        np.savez(OUT+"/final.npz",ids=np.array(cid),off=np.r_[0,np.cumsum([len(p) for p in P])],p=torch.cat(P).half().cpu().numpy());log("FINAL_DONE");sys.exit()
    U=np.array([sc(torch.ones(X.n[j],device=D),j) for j in range(len(ids))]);P=[None]*len(ids)
    for f in map(int,C["folds"]):
        for s in SD:
            net=fit(X,np.flatnonzero(fo!=f),100*s+f,PX);R=[]
            for j in np.flatnonzero(fo==f): p=pred(net,X,j);P[j]=p/NS+(0 if P[j] is None else P[j]);R.append(sc(p,j))
            log(f"fold {f} seed {s}: com %.3f inertia %.4f l1 %.4f"%tuple(np.mean(R,0))+f" | uniform {U[fo==f].mean(0).round(4)} {time.time()-t0:.0f}s");torch.save({k:v.half() for k,v in net.state_dict().items()},f"{OUT}/f{f}_s{s}.pt")
    h=[j for j in range(len(ids)) if P[j] is not None];T=np.array([sc(P[j],j) for j in h]);log(f"OOF {name} n={len(h)} com %.3f inertia %.4f l1 %.4f"%tuple(T.mean(0))+f" | uniform {U[h].mean(0).round(4)} | per fold {[T[fo[h]==f,0].mean().round(3) for f in range(3) if (fo[h]==f).any()]}")
    np.savez(OUT+"/oof.npz",ids=np.array([ids[j] for j in h]),score=T,uniform=U[h],off=np.r_[0,np.cumsum([X.n[j] for j in h])],p=torch.cat([P[j].half() for j in h]).cpu().numpy())
