import sys;tag=sys.argv[1];sys.argv=["gate.py",tag,"E"];from gate import *
J=[j for j in range(len(n)) if os.path.exists(f"ans/{tag}/{ids[j]}.npz")];R=region_fields(tag,J);p=np.ones(len(b))
P={}
for a in (.3,.5,.7,1.):
    for j in J: l=R[j][0];p[o[j]:o[j+1]]=np.exp(a*(l-l.max()))
    P[a]=offs(p)[J]
y=d[J];m=(offs(read("tree:e1"))[J]+np.load("ikr1.txt.npz")["sum5|l1"][J])/2;e=lambda g:np.linalg.norm(y-g,axis=1)
print("mean of trees and kernel %.3f"%e(m).mean(),{a:round(e(P[a]).mean(),3) for a in P});r=np.linalg.norm(P[.5],axis=1)
for lo,hi in ((0,1),(1,3),(3,6),(6,9),(9,30)):
    q=(r>=lo)&(r<hi);print(f"size of region offset (half) {lo}-{hi}: n {q.sum()} true size {np.linalg.norm(y[q],axis=1).mean():.2f} uniform {e(0*y)[q].mean():.2f} members {e(m)[q].mean():.2f} regions",{a:round(e(P[a])[q].mean(),2) for a in P},"half and half",round(e((m+P[.5])/2)[q].mean(),2))
g=e(P[.5])-e(m)
for t,k in (("regions much worse",np.argsort(-g)[:22]),("regions much better",np.argsort(g)[:8])):
    print(t)
    for i in k: print(ids[J[i]],"true",y[i].round(1),"members",m[i].round(1),"regions(.5)",P[.5][i].round(1),open(f"ans/{tag}/{ids[J[i]]}.txt").read().replace("\n"," ")[10:330])
