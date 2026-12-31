"""uiu, development: moment projection with six object-level targets (centre of mass, and second moments along the principal axes of the uniform solid): smallest KL change of a unit-mass field.
 python tilt6.py  -> scores for weights of the kernel predictions"""
import sys;AA=sys.argv[1:];sys.argv=["fe.py"];from fe import *
N=len(n);cv=sg(X)/n[:,None];kpc=pt/dg*100
E3=np.empty((N,3,3));Lu=np.empty((N,3));R0=X-cv[b];RR=np.empty_like(R0)
for j in range(N):
    a=slice(o[j],o[j+1]);q=R0[a];S=q.T@q/n[j];l,E=np.linalg.eigh(np.trace(S)*np.eye(3)-S);E3[j]=E;Lu[j]=l;RR[a]=q@E        # principal frame of the uniform solid
sc=np.sqrt(sg(RR**2)/n[:,None]);U_=RR/sc[b];PH=np.concatenate([U_,U_**2],1)                                                 # six statistics per voxel, about the centroid
def mom(p): return sg(nz(p)[:,None]*PH)
def tilt6(p,T,it=25,ridge=1e-3):
    p=nz(p);a=np.zeros((N,6));t=T
    for _ in range(it):
        e=(PH*a[b]).sum(1);m=np.maximum.reduceat(e,o[:-1]);q=p*np.exp(e-m[b]);q/=sg(q)[b];c=sg(q[:,None]*PH);r=PH-c[b];H=np.stack([sg(q[:,None]*r*r[:,[k]]) for k in range(6)],1)+np.eye(6)[None]*ridge;s=np.linalg.solve(H,(t-c-ridge*a)[...,None])[...,0];a+=s*np.minimum(1,1.0/(np.linalg.norm(s,axis=1)+1e-9))[:,None]
    return q
def second(I_rel):                                                  # predicted inertia about the centroid along the axes, relative change in % -> mean squares along the axes (in units of sc^2)
    I=Lu*(1+np.maximum(I_rel,-80)/100);return ((I.sum(1)/2)[:,None]-I).clip(.05*sc**2)/sc**2
if __name__=="__main__":
    com_off=lambda f,k:np.load(f)[k]/kpc[:,None];rot=lambda v:np.einsum("nk,nkj->nj",v,E3)/sc
    T6={};L=[lg(read(s)) for s in ("tree:e1","tree:s2","prism:tree")];MX={"E":L[0],"S":(L[1]+L[2])/2,"E+S":(L[0]+L[1])/2,"all":(L[0]+L[1]+L[2])/3}
    C=np.load("ikr1.txt.npz");kC=[k for k in C.files if k.startswith("sum5") and k.endswith("l1")][0];I=np.load("ikr3.txt.I.npz");print(kC,[k for k in I.files])
    for m,l0 in MX.items():
        p=nz(np.exp(l0));M=mom(p);show("mix "+m,score(p));tc=rot(C[kC]/kpc[:,None])
        for ki in (["base5|l1"] if m=="E" else ["S only|l1","geom+d28|l1"]):
            ts=second(I[ki])
            for wc,wi in ((.6,0),(0,.5),(.6,.3),(.6,.5),(.6,.7)): show(f"  tilt {m} {ki} com {wc} inertia {wi}",score(tilt6(p,np.c_[(1-wc)*M[:,:3]+wc*tc,(1-wi)*M[:,3:]+wi*ts])))
