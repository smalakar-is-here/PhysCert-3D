"""H200: voxel features of a pre-trained network (PhysXNet only, no XDen-1K label) for the closed-form head.
 python export41.py <pre.pt> <tag> <srf 0|1> <dev|conf> [vl=1]  -> up/ex_<tag>_<part>.npz: ids, off, F (log density + 32 principal components of the decoder features; basis from development objects)"""
import sys;P,TAG,SR,PART=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4];sys.argv=["train41.py","_export","head=slot","srf=1","d28=1"]+sys.argv[5:];from train41 import *
ids=sorted((i for i in FO if (FO[i]<3)==(PART=="dev")),key=int);X=Data(ids,False if PART=="conf" else True,R0+(("devS28.pt" if PART=="dev" else "confS28.pt").replace(".pt","_vl.pt" if C["vl"] else ".pt")));net=build();r=net.load_state_dict(torch.load(P,weights_only=True),strict=False);print("missing",r.missing_keys,"unexpected",r.unexpected_keys);net.eval();H={};net.dec.register_forward_hook(lambda m,i,y:H.__setitem__("y",y));C["srf"]=SR;Y=[];Q=[];t0=time.time()
with torch.no_grad():
    for j in range(len(ids)):
        n=X.n[j];y=0;p=0
        for ks in ((0,1,2,3),(4,5,6,7)):
            o=X.batch([j]*4,np.array(ks));o["has"]=torch.zeros_like(o["has"])
            with torch.autocast(D,torch.bfloat16): q,_=net(o,False)
            q=q.float().view(4,n);p=p+(q/q.mean(1,keepdim=True)).mean(0)/2;y=y+H["y"].float().view(4,n,-1).mean(0)/2
        Y.append(y.half().cpu());Q.append(p.cpu())
        if j%100==0: print(j,len(ids),round(time.time()-t0),"s",flush=True)
b="runs/ex_%s_pca.npz"%TAG
if PART=="dev": s=torch.cat([y[::23] for y in Y]).double();m=s.mean(0);w,v=torch.linalg.eigh(torch.cov((s-m).T));v=v[:,-32:].flip(1);np.savez(b,m=m.numpy(),v=v.numpy(),s=w[-32:].flip(0).sqrt().numpy())
z=np.load(b);m,v=(torch.tensor(z[k],device=D).float() for k in "mv");sc=float(z["s"][0]);F_=torch.cat([torch.cat([q.log()[:,None],((y.to(D).float()-m)@v/sc*3).cpu()],1).half() for q,y in zip(Q,Y)]).numpy()
f=R0+f"up/ex_{TAG}_{PART}.npz";np.savez(f,ids=np.array(ids),off=np.r_[0,np.cumsum(X.n)],F=F_);print("EXPORT_DONE",F_.shape,flush=True)
if PART=="dev":
    S=np.array([scores(q.to(D),X.batch([j],[0]))[0].cpu().numpy() for j,q in enumerate(Q)]);print("zero-shot (pre-training only) com %.3f inertia %.4f l1 %.4f"%tuple(S.mean(0)),flush=True)
