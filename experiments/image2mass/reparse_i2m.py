"""third reading of the image2mass test: weight, low and high from answers that leave out the field names.  python reparse_i2m.py <ans.jsonl> [out folder "weigh"]
Rules in this order, fixed from the format of the answers alone (no weight of a product is read):
 1 "weight_g": number, as in vlm_parse.py    2 the same names without quotation marks    3 the answer ends with three numbers separated by ", " in the order asked (low, high, weight) with low <= weight <= high
Without an answer folder: counts, and a check of rules 2 and 3 on the answers that rule 1 can read."""
import sys,re,json,os,numpy as np
def one(c,k,q):
    m=re.search((rf'"{k}"' if q else rf'\b{k}\b"?')+r'\s*[:=]\s*"?(-?\d[\d.,]*)',c)
    try: return float(m.group(1).rstrip(".,").replace(",",""))
    except Exception: return np.nan
N=r'"?~?(\d[\d,]*(?:\.\d+)?)\s*(?:g|grams)?"?'
def r1(c): return np.array([one(c,k,True) for k in ("weight_g","low_g","high_g")])
def r2(c): return np.array([one(c,k,False) for k in ("weight_g","low_g","high_g")])
def r3(c):
    m=re.search(N+r',\s+'+N+r',\s+'+N+r'[\s"\]\)\}`.]*$',c)
    if not m: return np.full(3,np.nan)
    l,h,w=[float(x.replace(",","")) for x in m.groups()];return np.array([w,l,h]) if 0<l<=w<=h else np.full(3,np.nan)
if __name__=="__main__":
    L=[json.loads(l) for l in open(sys.argv[1],encoding="utf-8")];n=dict(cat=[0]*4,house=[0]*4);ck=[0,0,0,0];bad=[]
    for r in L:
        c=r["ans"];s=r1(c);k=0 if s[0]>0 else None
        if k==0:
            a=r2(c);ck[0]+=1;ck[1]+=bool(a[0]==s[0]);v=re.sub(r'"?\b(low_g|high_g|weight_g)\b"?\s*:\s*',"",c);b=r3(v)
            if b[0]>0: ck[2]+=1;ck[3]+=bool(b[0]==s[0])
        else:
            for k,f in ((1,r2),(2,r3)):
                t=f(c)
                if t[0]>0: s=t;break
            else: k=3;s=np.full(3,np.nan);bad.append(c)
        n[r["set"]][k]+=1
        if len(sys.argv)>2: o=f"{sys.argv[2]}/{r['set']}/pr_0";os.makedirs(o,exist_ok=True);np.savez(f"{o}/{r['id']}.npz",g=np.r_[s,np.nan,np.nan]);open(f"{o}/{r['id']}.txt","w").write(c)
    print("read by rule 1, 2, 3, not readable",n);print(f"rule 2 agrees with rule 1 in {ck[1]} of {ck[0]}; rule 3, field names removed, in {ck[3]} of {ck[2]}")
    if len(sys.argv)==2: print("ends of unreadable answers:");[print("  ..."+ascii(b[-110:])) for b in bad[:25]]
