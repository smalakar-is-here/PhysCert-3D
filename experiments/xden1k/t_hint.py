import sys;sys.argv=["x","head=slot","srf=1","vl=1","bs=8"];from net41 import *;config(sys.argv[1:]);torch.cuda.set_per_process_memory_fraction(.25);X=PhysX();rs=np.random.default_rng(0);torch.manual_seed(0)
for r in range(3): t=time.time();o=X.batch(X.pick(rs,8),rs);torch.cuda.synchronize();print("batch",round(time.time()-t,3),"s",o["vl"].shape,len(o["bi"]))
bi,n=o["bi"],o["B"];p=(o["vl"][:,0]).exp();q=p/seg(p,bi,n)[bi];c,_=moments(q,AX[o["w"]],bi,n);k=o["pitch"]/o["diag"]*100
for name,v in (("hint field",c),("uniform",o["c"])): print(name,((v-o["com"]).norm(dim=1)*k).tolist())
net=build().train()
with torch.autocast(D,torch.bfloat16): print(net(o,True)[0].shape,round(torch.cuda.max_memory_allocated()/1e9,2),"GB")
