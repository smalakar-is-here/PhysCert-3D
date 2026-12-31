"""Check of the vectorised code (net41) against the per-object code (train40, slots) with the same weights and the same objects."""
import sys;sys.argv=["x","cmp"]
from net41 import *;import net41 as N,scipy.ndimage as nd
torch.cuda.set_per_process_memory_fraction(.36)
import train40 as T,slots
torch.cuda.set_per_process_memory_fraction(.36)
X=PhysX();rs=np.random.default_rng(3);torch.manual_seed(3)
for h in ("slot","plain"):
    C["head"]=T.C["head"]=h;a=Net().to(D);b=T.Net().to(D)
    with torch.no_grad():
        for p in a.parameters(): p.add_(torch.randn_like(p)*.02)
    b.load_state_dict(a.state_dict());a.eval();b.eval();idx=X.pick(rs,4);o=X.batch(idx,rs,np.array([0,3,5,6]));B=[]
    for j in range(4):
        m=o["bi"]==j;B.append(dict(w=o["w"][m],geo=o["geo"][m],desc=o["desc"][j],c=o["c"][j],rg=o["rg"][j],half=o["half"][j],mid=o["mid"][j],pitch=float(o["pitch"][j]),diag=float(o["diag"][j]),y=o["y"][m],com=o["com"][j],I=o["I"][j],iou=1.,lab=o["lab"][m],pd=o["pd"][j]))
    with torch.no_grad(),torch.autocast(D,torch.bfloat16): p,A=a(o,False);d,Aq=b(B,False)
    L,s=physics_loss(p.float(),o);L0,s0=T.loss_fn([x.float() for x in d],Aq,B);print(h,"max density difference",float((torch.cat(d)-p).abs().max()),"physics loss",float(L),float(L0),s.tolist(),s0)
    if A: print("part loss (all voxels / 3000 samples, five draws)",float(part_loss(A,o)),[round(float(slots.part_loss(Aq,B)),4) for _ in range(5)])
# geometry channels of one object against scipy
j=0;m=(o["bi"]==j);S=np.zeros(Z**3,bool);S[o["w"][m].cpu().numpy()]=True;S=S.reshape(Z,Z,Z);w=o["w"][m].cpu().numpy();dep=nd.distance_transform_edt(S).ravel()[w];print("depth max diff",abs(dep/10-o["geo"][m][:,1].cpu().numpy()).max());e=S&nd.binary_dilation(~S,nd.generate_binary_structure(3,3));dn=nd.distance_transform_edt(~e).ravel()[w]
print("surface diff",(e.ravel()[w]!=(o["geo"][m][:,0].cpu().numpy()>0)).sum(),"near max diff",abs(dn/10-o["geo"][m][:,4].cpu().numpy()).max(),"box",abs(nd.uniform_filter(S.astype(np.float32),21,mode="constant").ravel()[w]-o["geo"][m][:,6].cpu().numpy()).max())
