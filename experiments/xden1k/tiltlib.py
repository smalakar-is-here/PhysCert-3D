"""Moment projection for one object: the unit-mass field closest to p in Kullback-Leibler divergence whose centre of mass and second moments equal given values.
q(x) ~ p(x) exp(a.u + b.u^2), u = coordinates in the principal frame of the uniform solid, scaled to unit variance; damped Newton steps on (a, b)."""
import numpy as np
def frame(w):
    X=np.stack([w//4096,(w//64)%64,w%64],1)+.5;c=X.mean(0);r=X-c;S=r.T@r/len(w);l,E=np.linalg.eigh(np.trace(S)*np.eye(3)-S);y=r@E;sc=np.sqrt((y**2).mean(0));return E,l,sc,y/sc
def project(w,p,vox,com=None,wc=0.,inertia=None,wi=0.,it=60,ridge=1e-3):
    """vox: voxel pitch in % of the object's diagonal; com: predicted offset from the uniform centroid (% of the diagonal); inertia: predicted change (%) of the inertia about that centroid along the principal axes; wc, wi: weights of the predictions against the field's own moments"""
    p=np.asarray(p,np.float64);p=p/p.sum();E,l,sc,u=frame(np.asarray(w,np.int64));F=np.c_[u,u*u];M=p@F;T=M.copy()
    if com is not None and wc: T[:3]=(1-wc)*M[:3]+wc*((np.asarray(com,float)/vox)@E)/sc
    if inertia is not None and wi: I=l*(1+np.maximum(np.asarray(inertia,float),-80)/100);T[3:]=(1-wi)*M[3:]+wi*(I.sum()/2-I).clip(.05*sc**2)/sc**2
    a=np.zeros(6);q=p
    for _ in range(it):
        e=F@a;q=p*np.exp(e-e.max());q/=q.sum();c=q@F;g=T-c-ridge*a
        if np.abs(g).max()<1e-6: break
        r=F-c;s=np.linalg.solve((r*q[:,None]).T@r+np.eye(6)*ridge,g);a=a+s*min(1.,1./(np.linalg.norm(s)+1e-12))
    return q
