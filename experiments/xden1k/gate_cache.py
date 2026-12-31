"""uiu, development: object-level quantities for the gated fusion -> gate_<tag>.npz.  python gate_cache.py <answers tag>   (offsets in % of the diagonal from the uniform centroid)"""
import sys;tag=sys.argv[1];sys.argv=["gate.py",tag,"E"];from gate import *
J=[j for j in range(len(n)) if os.path.exists(f"ans/{tag}/{ids[j]}.npz")];R=region_fields(tag,J);p=np.ones(len(b));O={}
for a in (.3,.5,.7,1.):
    for j in J: l=R[j][0];p[o[j]:o[j+1]]=np.exp(a*(l-l.max()))
    O[f"R{a}"]=offs(p)[J]
for s in ("tree:e1","tree:s2","prism:tree","prism:neural","net:pS","net:pE"): O[s]=offs(read(s))[J]
O["hybrid"]=offs(np.exp((lg(read("prism:tree"))+lg(read("prism:neural")))/2))[J];O["sum5"]=np.load("ikr1.txt.npz")["sum5|l1"][J];O["baseS"]=np.load("ikr4.txt.npz")["base5+S+hid.d28|l1"][J]
Z=evidence(R,J,dict(R=O["R1.0"],m=(O["tree:e1"]+O["sum5"])/2));np.savez(f"gate_{tag}.npz",ids=np.array([ids[j] for j in J]),fold=fold[J],y=d[J],Z=Z,**O);print("CACHED",len(J))
