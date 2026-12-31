"""uiu, development: a mixture of fields moved by the moment projection towards averaged kernel predictions.
 python tiltdev.py "<source>[,<source>...]" "<npz~key>[,<npz~key>...]" "<npz~key>[,...]" "<wc>:<wi>[,...]" [out.npz]      (sources as in fe.py; the last weight pair is saved)"""
import sys;AA=sys.argv[1:];sys.argv=["fe.py"];from fe import *;from tiltlib import project
L=AA[0].split(",");p=nz(np.exp(sum(lg(read(s)) for s in L)/len(L)));f=lambda a:sum(np.load(x.split("~")[0])[x.split("~")[1]] for x in a.split(","))/len(a.split(","));C,I=f(AA[1]),f(AA[2]);v=pt/dg*100;B=score(p);H=score(np.exp((lg(read("prism:tree"))+lg(read("prism:neural")))/2));show("PRISM hybrid",H);show("mix "+AA[0][:44],B)
for ww in AA[3].split(","):
    wc,wi=map(float,ww.split(":"));q=np.empty(len(b))
    for j in range(len(n)): a=slice(o[j],o[j+1]);q[a]=project(w[a],p[a],v[j],C[j],wc,I[j],wi)
    s=score(q);show(f"  centre {wc} inertia {wi}",s);print("     against PRISM hybrid: com %+.4f p=%.4f inertia %+.5f p=%.4f"%((s-H)[:,0].mean(),flip((s-H)[:,0]),(s-H)[:,1].mean(),flip((s-H)[:,1])),flush=True)
if len(AA)>4: np.savez(AA[4],ids=np.array(ids),off=o,p=q.astype(np.float32),score=s)
