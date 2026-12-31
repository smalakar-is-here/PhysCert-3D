"""uiu, development only: zero-shot value of the region answers (X5/X7).  python askeval.py <answers dir> [print]
Field: every solid voxel takes the density of the region of its nearest exterior voxel (distance-weighted); offset of its centre of mass against the truth."""
import sys;A=sys.argv[1:];sys.argv=["fe.py"];from fe import *
from scipy import ndimage
k=pt/dg*100;cv=sg(X)/n[:,None];d=(z["com"]-cv)*k[:,None];T=(sg(nz(read("tree:e1"))[:,None]*X)-cv)*k[:,None];J=[j for j in range(len(n)) if os.path.exists(f"{A[0]}/{ids[j]}.npz")];P=np.zeros((len(J),3));bad=0
for r,j in enumerate(J):
    q=np.load(f"{A[0]}/{ids[j]}.npz");D=q["d"].copy();bad+=np.isnan(D).any();D=np.where(np.isnan(D),np.nanmedian(D) if np.isfinite(D).any() else 1,D).clip(.02,12);W=w[o[j]:o[j+1]];e,a=q["e"],q["a"].astype(int);S=np.stack([ndimage.distance_transform_edt((lambda t:(t.__setitem__(e[a==g],False),t)[1])(np.ones(64**3,bool)).reshape((64,)*3)).ravel()[W] for g in range(len(D))],1);u=np.exp(-(S-S.min(1,keepdims=True))/3);u/=u.sum(1,keepdims=True);p=np.exp(u@np.log(D));p/=p.sum();P[r]=((p[:,None]*X[o[j]:o[j+1]]).sum(0)-cv[j])*k[j]
dj,tj=d[J],T[J];e=lambda g:np.linalg.norm(dj-g,axis=1).mean();sgn=lambda v:(abs(dj[:,1])*(np.sign(v)==np.sign(dj[:,1]))).sum()/abs(dj[:,1]).sum()
print(A[0],"n",len(J),"incomplete",bad,"| uniform %.3f trees %.3f"%(e(0),e(tj)),"| corr_y regions %.3f trees %.3f"%(np.corrcoef(P[:,1],dj[:,1])[0,1],np.corrcoef(tj[:,1],dj[:,1])[0,1]),"| sign %.3f %.3f"%(sgn(P[:,1]),sgn(tj[:,1])))
print("err of c*regions",{c:e(c*P).round(3) for c in (.1,.2,.3,.5,.7,1)},"| trees + c*regions",{c:e(.8*tj+c*P).round(3) for c in (0,.05,.1,.15,.2,.3)})
if len(A)>1:
    for r in np.argsort(-abs(dj[:,1]))[:int(A[1])]: print(ids[J[r]],"true %.1f trees %.1f regions %.1f |"%(dj[r,1],tj[r,1],P[r,1]),open(f"{A[0]}/{ids[J[r]]}.txt").read().replace("\n"," ")[:420])
