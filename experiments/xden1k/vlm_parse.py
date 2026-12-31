"""uiu: answers of the larger vision-language model (X9) -> the formats used so far.  python vlm_parse.py <tag> <folder with ans_*.jsonl>
 region  -> ans/<tag>/<id>.npz (e, a from ans/ask; d: density per region; g: hollow)       weigh<k> -> weigh/<set>/<tag>_<k>/<id>.npz (g: weight, low, high, sum, usual in grams)"""
import sys,os,glob,json,re,numpy as np
T,F=sys.argv[1:3];n={};bad={};sec={}
def num(c,k):
    m=re.search(rf'"{k}"\s*:\s*"?(-?[\d.,]+)',c)
    try:return float(m.group(1).replace(",",""))
    except Exception:return np.nan
for f in sorted(glob.glob(F+"/**/ans_*.jsonl",recursive=True)):
    for l in open(f):
        r=json.loads(l);j,i,c=r["job"],r["id"],r["ans"];n[j]=n.get(j,0)+1;sec.setdefault(j,[]).append(r["s"])
        if j=="region":
            with np.load(f"ans/ask/{i}.npz") as z:e,a=z["e"],z["a"]
            R=int(a.max())+1;d=np.full(R,np.nan);m=re.search(r'"regions"\s*:\s*\{',c)
            for w in re.finditer(r'"(\d+)"\s*:\s*\[\s*"[^"]*"\s*,\s*"?(-?[\d.]+)',c[m.end():] if m else c):
                k=int(w.group(1))-1
                if 0<=k<R:
                    try: d[k]=float(w.group(2))
                    except ValueError: pass
            bad[j]=bad.get(j,0)+int(np.isnan(d).any());os.makedirs(f"ans/{T}",exist_ok=True);np.savez(f"ans/{T}/{i}.npz",e=e,a=a,d=d,g=np.array([num(c,"hollow"),np.nan]));open(f"ans/{T}/{i}.txt","w").write(c)
        else:
            o=f"weigh/{r['set']}/{T}_{j[-1]}";os.makedirs(o,exist_ok=True);g=np.array([num(c,k) for k in ("weight_g","low_g","high_g","sum_g","usual_g")]);bad[j]=bad.get(j,0)+int(not g[0]>0);np.savez(f"{o}/{i}.npz",g=g);open(f"{o}/{i}.txt","w").write(c)
print("answers",n,"incomplete",bad,"median seconds",{k:float(np.median(v)) for k,v in sec.items()})
