"""uiu, development only: how much of the centre-of-mass error lies along each axis, and how well object-level regressors predict the signed vertical offset."""
import sys;A=sys.argv[1:];sys.argv=["fe.py"];from fe import *
from sklearn.linear_model import RidgeCV;from sklearn.preprocessing import StandardScaler;from sklearn.pipeline import make_pipeline
com=lambda q:sg(nz(q)[:,None]*X);k=(pt/dg*100)[:,None];u=com(np.ones(len(b)));d=(z["com"]-u)*k;E={s:(com(read(s))-u)*k for s in A}
sgn=lambda a:(np.abs(d[:,1])*(np.sign(a)==np.sign(d[:,1]))).sum()/np.abs(d[:,1]).sum()
print("mean |offset| per axis",np.abs(d).mean(0).round(3),"mean signed",d.mean(0).round(3),"long axis is y:",np.mean([np.argmax(np.ptp(X[o[j]:o[j+1]],axis=0))==1 for j in range(len(n))]).round(3))
err=lambda g:np.linalg.norm(d-g,axis=1).mean()
for s,g in E.items(): print(f"{s:14s} err {err(g):.3f} corr_y {np.corrcoef(g[:,1],d[:,1])[0,1]:.3f} weighted sign accuracy {sgn(g[:,1]):.3f} with true sign {np.linalg.norm(d-np.c_[g[:,0],np.abs(g[:,1])*np.sign(d[:,1]),g[:,2]],axis=1).mean():.3f}")
F=[np.load(f"f40/{i}.npz") for i in ids];G=np.stack([np.r_[f["glob"],f["photo"]] for f in F]).astype(float);gl,ph=G[:,:1152],G[:,1152:]
D28=np.stack([np.load(f"root/processed/xden/{i}/descriptors.npz")["values"] for i in ids])
def prof(j):                                                     # section areas along y in 24 slices of the box height, normalised
    x=X[o[j]:o[j+1],1];h=(x-x.min()+.5)/(np.ptp(x)+1);a=np.histogram(h,24,(0,1))[0].astype(float);return np.r_[np.log1p(a/a.mean()),h.mean()-.5,((h-h.mean())**2).mean()**.5]
Pf=np.stack([prof(j) for j in range(len(n))]);y1=d[:,1];S={"glob":gl,"photo":ph,"glob+photo":G,"profile":Pf,"d28":D28,"photo+profile":None}
def ridge(Fs,y):
    p=np.zeros(len(y))
    for f in range(3):
        tr=fold!=f;Z=[(lambda q:(q-q[tr].mean(0))/(q[tr].std(0)+1e-9)/np.sqrt(q.shape[1]))(q) for q in Fs];x=np.concatenate(Z,1);r=RidgeCV(np.logspace(-3,4,30)).fit(x[tr],y[tr]);p[~tr]=r.predict(x[~tr])
    return p
B=E[A[0]] if A else np.zeros_like(d);R={}
for nme,Fs in dict(glob=[gl],photo=[ph],globphoto=[gl,ph],profile=[Pf],d28=[D28],all=[gl,ph,Pf,D28]).items():
    p=ridge(Fs,y1);R[nme]=p;c=B.copy();c[:,1]=p;print(f"ridge {nme:10s} corr {np.corrcoef(p,y1)[0,1]:.3f} sign {sgn(p):.3f} err {err(c):.3f}",*[f"| w{w} {err(np.c_[B[:,0],(1-w)*B[:,1]+w*p,B[:,2]]):.3f}" for w in (.3,.5,.7)])
np.savez("axis1.npz",d=d,u=u,**{k.replace(":","_"):v for k,v in E.items()})
