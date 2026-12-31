"""Part supervision for the slot head: slot 0 is empty space, slots 1..K are matched one-to-one to the true parts, then cross-entropy on the partition
and a log-density term per matched slot."""
import torch,torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
def part_loss(A,B,npt=3000,wr=.3):
    """A: list of (logits [K+1,n], density [K]); B objects need lab (0 empty, 1.. part) and pd (relative density; index 0 = empty)."""
    T=0.;m=0
    for (l,r),o in zip(A,B):
        if "lab" not in o: continue
        g=torch.randint(l.shape[1],(npt,),device=l.device);lg=l[:,g].log_softmax(0);y=o["lab"][g];u,c=torch.unique(y[y>0],return_counts=True);K=len(r)
        if len(u)>K: u=u[c.argsort(descending=True)[:K]]
        t=torch.zeros_like(y);w=torch.ones(len(y),device=l.device)
        if len(u):
            H=(y[None]==u[:,None]).float();a=lg[1:].exp();cost=-(H@lg[1:].T)/H.sum(1,keepdim=True)+2*(1-2*(H@a.T)/(H.sum(1,keepdim=True)+a.sum(1)[None]+1));i,j=linear_sum_assignment(cost.detach().float().cpu().numpy())
            j=torch.tensor(j,device=l.device)
            for p,k in zip(u,j): t[y==p]=k+1
            known=(y==0)|torch.isin(y,u);cnt=torch.bincount(y,minlength=int(y.max())+1).float();w=known.float()/cnt[y].clamp_min(1).sqrt();w=w/w.sum().clamp_min(1e-6)
            d=1-2*(H*a[j]).sum(1)/(H.sum(1)+a[j].sum(1)+1);T=T+d.mean()+wr*F.smooth_l1_loss((r[j]+1e-3).log(),(o["pd"][u]+1e-3).log().clamp(-5,3))
        else: w=w/w.sum()
        T=T+(F.nll_loss(lg.T,t,reduction="none")*w).sum();m+=1
    return T/max(m,1)
