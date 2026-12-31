"""uiu, development: many weights of the moment projection with tiltlib.  python tilt7.py <mix: E|S|P|SP|ALL> <com npz~key> <inertia npz~key>"""
import sys;AA=sys.argv[1:];sys.argv=["fe.py"];from fe import *;from tiltlib import project
L={"E":["tree:e1"],"S":["tree:s2"],"P":["prism:tree"],"SP":["tree:s2","prism:tree"],"ES":["tree:e1","tree:s2"],"ALL":["tree:e1","tree:s2","prism:tree"]}[AA[0]];p=nz(np.exp(sum(lg(read(s)) for s in L)/len(L)));f=lambda a:np.load(a.split("~")[0])[a.split("~")[1]];C,I=f(AA[1]),f(AA[2]);v=pt/dg*100;B=score(p);show("mix "+AA[0],B)
for wc,wi in ((.5,0),(0,.5),(.5,.3),(.5,.5),(.7,.5),(.5,.7)):
    q=np.empty(len(b))
    for j in range(len(n)): a=slice(o[j],o[j+1]);q[a]=project(w[a],p[a],v[j],C[j],wc,I[j],wi)
    s=score(q);show(f"  com {wc} inertia {wi}",s);print("     against",AA[0],"com %.4f p=%.4f inertia %.5f p=%.4f"%((s-B)[:,0].mean(),flip((s-B)[:,0]),(s-B)[:,1].mean(),flip((s-B)[:,1])),flush=True)
