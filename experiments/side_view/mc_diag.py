"""Diagnosis only (after the Monte Carlo): splits the Part B cells at t/diam = .02 and .05 by solid type, same seeds and same draws."""
import sys; sys.path.insert(0,'..'); import numpy as np, mc_hull as M, math
from multiprocessing import Pool
def f(a):
    i,j=a; g=np.random.default_rng([77,i,j]); gold=180*(3-5**.5); s0,s1=math.sin(math.radians(12)),math.sin(math.radians(72)); el=[math.degrees(math.asin(s0+(k+.5)/12*(s1-s0))) for k in range(12)]; r=[]
    for _ in range(200):
        V,ai,sym=M.solid(g,1.); h=V[:,:2]; dm=max(np.linalg.norm(h-p,axis=1).max() for p in h); V=V.copy(); V[:,2]*=M.TD[i]*dm/np.ptp(V[:,2]); o=g.uniform(0,360); D=[M.cam(e,o+gold*k) for k,e in enumerate(el)]; u=g.uniform(0,360)
        if M.PS[j] is not None: D.append(M.cam(M.PS[j],u))
        r.append((sym,)+M.score(V,M.hull(V,D)))
    r=np.array(r,float); ok=(r[:,2]<=5)&(r[:,3]<=.25); q=r[:,0]>0; return M.TD[i],M.PS[j],dict(prism_pass=round(ok[q].mean(),2),prism_vr=round(np.median(r[q,1]),2),prism_d=round(np.median(r[q,3]),2),poly_pass=round(ok[~q].mean(),2),poly_vr=round(np.median(r[~q,1]),2),poly_d=round(np.median(r[~q,3]),2),poly_com=round(np.median(r[~q,2]),2))
if __name__=="__main__":
    with Pool(3) as p:
        for x in p.map(f,[(i,j) for i in (0,1) for j in (0,1,2,3,4,7)],chunksize=1): print(x)
