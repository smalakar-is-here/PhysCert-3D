"""uiu (~/physcert3d_paper2/xden), AFTER the one scoring: description only, nothing here was planned and nothing is a claim.  python after_i2m.py"""
import csv,re,numpy as np;Z=np.load("../i2m/locked/scores.npz");ob,m,k=Z["obj"],Z["ln_mass"],Z["has_pub"];O=sorted(set(ob));M=np.array([m[ob==o][0] for o in O]);N=("ours","no_vlm","dimmix","answers","image2mass");rg=np.random.default_rng(0)
U={n:np.array([Z[n][k&(ob==o)].mean() for o in O])-M for n in N}
R=list(csv.reader(open("../i2m/truth/weights.csv",encoding="utf-8")))[1:];nm=lambda s:re.sub(r"[^a-z0-9 ]","",s.lower()).strip().replace(" ","_");H={nm(r[0]):np.log([float(x)*.45359237 for x in r[6:10]]) for r in R};h=np.stack([H[o] for o in O])-M[:,None]
for j in range(4): print("person",j+1,"ALDE %.3f"%np.abs(h[:,j]).mean())
print("mean of the logs of four people ALDE %.3f; mean of the pounds %.3f"%(np.abs(h.mean(1)).mean(),np.abs(np.log(np.exp(h).mean(1))).mean()))
for n in N: d=U[n];print(f"{n:11s} multi ALDE {np.abs(d).mean():.3f} median signed {np.median(d):+.3f} mean signed {d.mean():+.3f} ALDE without its median offset {np.abs(d-np.median(d)).mean():.3f}")
def flip(d): t=np.concatenate([np.abs((rg.integers(0,2,(5000,len(d)))*2-1)@d) for _ in range(40)]);return ((t>=abs(d.sum())*(1-1e-9)).sum()+1)/200001
for a,b in (("answers","image2mass"),("answers","ours"),("ours","no_vlm")): d=np.abs(U[a])-np.abs(U[b]);print("UNPLANNED",a,"-",b,"%.3f, lower on %d of 56, p %.3f"%(d.mean(),(d<0).sum(),flip(d)))
i=np.argsort(-np.abs(U["ours"]))[:10];print("largest errors of ours (log):",[(O[j],round(float(U["ours"][j]),2),round(float(np.exp(M[j])*1000))) for j in i])
