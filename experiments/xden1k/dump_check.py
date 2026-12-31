"""H200: reference values for the JAX port: random weights, one PhysXNet object without jitter -> check.npz"""
import sys;SRF=len(sys.argv)>1;from net41 import *;import net41 as N
torch.cuda.set_per_process_memory_fraction(.1)
C['srf']=int(SRF);X=PhysX();torch.manual_seed(5);net=build()
with torch.no_grad():
    for p in net.parameters(): p.add_(torch.randn_like(p)*.02)
net.eval()
class Z0:
    def normal(s,size): return np.zeros(size)
rn=torch.randn;i=int(X.pick(np.random.default_rng(11),1)[0]);torch.randn=lambda *a,**k:torch.zeros(*a,**k);o=X.batch([i],Z0(),np.array([0]));torch.randn=rn
with torch.no_grad(),torch.autocast(D,torch.bfloat16): p,A=net(o,False)
l,_=physics_loss(p.float(),o);d={"P."+k:v.detach().cpu().numpy() for k,v in net.state_dict().items()};w=o["w"].cpu().numpy()
def dn(v): v=v.float().cpu().numpy();r=np.zeros((V,)+v.shape[1:],np.float32);r[w]=v;return r
for k in ("geo","y")+(("srf",) if SRF else ()): d["o."+k]=dn(o[k])
for k in ("desc","c","rg","half","mid","pitch","diag","com","I"): d["o."+k]=o[k][0].cpu().numpy()
np.savez("checkS.npz" if SRF else "check.npz",lab8=X.L[i].numpy(),dens=X.T[i].cpu().numpy(),dim=float(X.dim[i]),p=dn(p),phys=float(l),part=float(part_loss(A,o)),**d);print("CHECK_DUMPED",i,len(w),float(l),float(part_loss(A,o)))
