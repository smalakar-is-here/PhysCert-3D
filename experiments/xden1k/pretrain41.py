"""H200: pre-training on PhysXNet part-density grids.  python pretrain41.py <name> steps=N head=slot ...  -> runs/<name>/pre.pt"""
import sys;from net41 import *;config(sys.argv[2:]);torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".97")))
O=f"runs/{sys.argv[1]}";os.makedirs(O,exist_ok=True);X=PhysX();torch.manual_seed(7);rs=np.random.default_rng(7);net=build();N=C["steps"];t0=time.time();S=0
if C["init"]: print("init",net.load_state_dict(torch.load(C["init"],weights_only=True),strict=False))
T=Trainer(net,N,.05);print(json.dumps(C),X.n,"objects",sum(p.numel() for p in net.parameters())/1e6,"M parameters",flush=True)
@torch.no_grad()
def ev():
    own=[p.detach().clone() for p in T.P];torch._foreach_copy_(T.P,T.E);net.eval();R=[];r2=np.random.default_rng(1);torch.manual_seed(1)
    for a in range(0,256,16):
        o=X.batch(X.hold[a:a+16],r2,np.zeros(16,int))
        with torch.autocast(D,torch.bfloat16): p,_=net(o,False)
        bi,n=o["bi"],o["B"];q=p/seg(p,bi,n)[bi];x=AX[o["w"]];c,_=moments(q,x,bi,n);y=o["y"]/seg(o["y"],bi,n)[bi];k=o["pitch"]/o["diag"]*100;R.append(torch.stack([(c-o["com"]).norm(dim=1)*k,(o["c"]-o["com"]).norm(dim=1)*k,seg((q-y).abs(),bi,n)],1))
    torch._foreach_copy_(T.P,own);net.train();return torch.cat(R).mean(0).cpu().numpy().round(4)
for t in range(N):
    S=S+T.step(X.batch(X.pick(rs,C["bs"]),rs),.9995);k=100 if t<500 else 500
    if t%k==k-1: print(t+1,"voxel %.3f com %.2f inertia %.3f part %.3f"%tuple((S/k).tolist()),round(time.time()-t0),"s",round(torch.cuda.max_memory_allocated()/1e9,1),"GB",flush=True);S=0
    if t%2500==2499 or t==N-1: st=torch.get_rng_state(),torch.cuda.get_rng_state();print("HELD-OUT com, uniform com, l1",ev(),flush=True);torch.set_rng_state(st[0]);torch.cuda.set_rng_state(st[1]);torch.save(T.ema(),O+"/pre.t");os.replace(O+"/pre.t",O+"/pre.pt")
print("PRE_DONE",flush=True)
