"""uiu (~/physcert3d_paper2/xden): lock and score paths of l1_i2m.py with made-up weights, in ../i2m/locked_rehearsal/.  python rehearse_i2m.py
The made-up weight is the size-box volume times a random density; no true weight is read. No prediction is printed."""
import sys,json,re,os,shutil,numpy as np
src=open("l1_i2m.py").read();assert src.count('LK=I+"locked/"')==1;src=src.replace('LK=I+"locked/"','LK=I+"locked_rehearsal/"');D="../i2m/locked_rehearsal/";assert not os.path.exists(D),"exists";os.makedirs(D)
json.dump(dict(runs=["p3_0","p3_1"],top=1),open(D+"spec.json","w"));H=json.load(open("../i2m/house_ids.json"));r=np.random.default_rng(5);T={}
for f,i in H.items():
    o=re.sub(r"_\d+\.\w+$","",f)
    if o not in T: T[o]=float(np.prod(json.load(open(f"../i2m/pics/p/{i}/meta.json"))["cm"])*1e-6*np.exp(r.normal(5.5,.8)))
json.dump(T,open(D+"truth_made_up.json","w"));print(len(H),"photos",len(T),"objects")
for a in (["lock",D+"spec.json"],["score",D+"truth_made_up.json"]): sys.argv=["x"]+a;exec(src,{"__name__":"r"})
for a in (["lock",D+"spec.json"],["score",D+"truth_made_up.json"]):
    sys.argv=["x"]+a
    try: exec(src,{"__name__":"r"});print("SECOND",a[0],"WAS NOT REFUSED")
    except AssertionError: print("second",a[0],"refused, as it should be")
