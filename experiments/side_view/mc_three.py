"""Are the 3 draws above the 1e-4 % centroid threshold rounding? Recompute each hull after rotating the scene about z by random angles (same geometry)."""
import sys, math; sys.path.insert(0,'..'); import numpy as np, mc_hull as M
W={0.170464:0,0.046496:0,0.029152:0}
for s in range(200):
    g=np.random.default_rng([2026,s])
    for _ in range(100):
        t=math.exp(g.uniform(math.log(.02),math.log(2))); V,a,sym=M.solid(g,t); n=g.choice([4,6,8,12,20,30]); phi=g.uniform(5,40); el=np.degrees(np.arcsin(g.uniform(math.sin(math.radians(phi)),math.sin(math.radians(75)),n))); az=g.uniform(0,360,n); psi,ap=g.uniform(0,30),g.uniform(0,360)
        if any(abs(t-k)<6e-7 for k in W):
            out=[]
            for r in (0,17.3,101.9,203.7,311.1):
                c,q=math.cos(math.radians(r)),math.sin(math.radians(r)); R=np.array([[c,-q,0],[q,c,0],[0,0,1]]); X=V@R.T
                out.append(tuple(float('%.1e'%M.score(X,M.hull(X,[M.cam(e,z+r) for e,z in zip(E,Z)]))[1]) for E,Z in ((el,az),(np.r_[el,psi],np.r_[az,ap]))))
            print(round(t,6),out)
