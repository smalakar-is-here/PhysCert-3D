# independent recomputation in plain Python: no shared code with final_all.py
import csv, json, math, zipfile, hashlib, random
z=zipfile.ZipFile("../abo500/abo_500.zip"); S=json.loads(z.read("abo_500/splits.json")); W=json.loads(z.read("abo_500/filtered_product_weights.json")); R=list(csv.DictReader(open("test_locked.csv"))); print("hash", hashlib.sha256(open("test_locked.csv","rb").read()).hexdigest()[:16])
print("scenes = official test list:", [r["scene"] for r in R]==S["test"], len(set(S["test"])&set(S["train"]+S["val"])), "overlap; labels found directly:", sum(s in W for s in S["test"]))
def m(k, rows=R):
    a=l=p=q=0
    for r in rows: t=float(W.get(r["scene"],W.get(r["scene"].split("_")[0]))); x=min(100,max(.01,float(r[k]))); a+=abs(x-t); l+=abs(math.log(x/t)); p+=abs(x-t)/t; q+=min(x/t,t/x)
    n=len(rows); return [round(v/n,4) for v in (a,l,p,q)]
for k in ("primary","plain","dimmix_s90","tuned_only"): print(k,m(k))
T=[float(W.get(s,W.get(s.split("_")[0]))) for s in S["test"]]; print("test label range",min(T),max(T),"median",sorted(T)[50])
import numpy as np; from scipy.stats import wilcoxon; e=lambda k:np.array([abs(math.log(min(100,max(.01,float(r[k])))/t)) for r,t in zip(R,T)])
for a,b in (("primary","plain"),("primary","dimmix_s90"),("primary","gb_GE")): d=e(a)-e(b); I=np.random.default_rng(42).integers(0,100,(10000,100)); print(a,"-",b,d.mean().round(4),np.percentile(d[I].mean(1),[2.5,97.5]).round(4),"one-sided p",round(float(wilcoxon(d,alternative="less").pvalue),4))
o=np.argsort(-e("primary"))[:6]; print("largest errors:",[(R[i]["scene"],round(T[i],2),round(float(R[i]["primary"]),2)) for i in o])
