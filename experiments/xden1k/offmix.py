"""uiu, development: averages of object-level centre-of-mass predictions (percent of the diagonal), trees and kernels; paired sign-flip test against the PRISM rerun trees.  python offmix.py"""
import sys;sys.argv=["fe.py"];from fe import *;import itertools
kpc=pt/dg*100;cv=sg(X)/n[:,None];off_=lambda p:(sg(nz(p)[:,None]*X)-cv)*kpc[:,None];d=(com-cv)*kpc[:,None];e=lambda g:np.linalg.norm(g-d,axis=1)
P={s:off_(read(s)) for s in ("tree:e1","tree:s2","tree:ea","tree:sa","prism:tree")}
for f,ks in (("ikr1.txt.npz",("sum5|l1","sum5|l2")),("ikr4.txt.npz",("S only|l1","base5+S|l1","base5+S+hid.d28|l1","base5+S+hid.d28|l2"))):
    q=np.load(f);[P.__setitem__("ikr:"+k,q[k]) for k in ks if k in q.files]
if __name__=="__main__":
    B=e(P["prism:tree"]);[print(f"{k:28s} {e(v).mean():.3f}") for k,v in P.items()];K="ikr:base5+S+hid.d28|l1"
    for c in (("tree:s2","prism:tree"),("tree:s2","prism:tree",K),("tree:s2","prism:tree",K,K),("tree:s2","prism:tree",K,"ikr:sum5|l1"),("tree:s2","prism:tree","tree:e1",K,"ikr:sum5|l1"),("tree:s2","prism:tree","tree:sa",K,"ikr:sum5|l1"),("tree:s2","prism:tree","tree:ea","tree:sa",K,"ikr:sum5|l1"),("tree:e1","ikr:sum5|l1"),("tree:e1","tree:ea","ikr:sum5|l1")):
        for s in (1,1.1): g=s*sum(P[k] for k in c)/len(c);x=e(g);print(f"{x.mean():.3f} against PRISM trees {(x-B).mean():+.3f} p={flip(x-B):.4f} scale {s} |"," + ".join(c),flush=True)
