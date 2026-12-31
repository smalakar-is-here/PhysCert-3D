"""uiu: the lock with parallel candidate fits must give the predictions of the first rehearsal, bit for bit.  python rehearse2_i2m.py"""
import sys,json,os,numpy as np
src=open("l1_i2m_new.py").read();assert src.count('LK=I+"locked/"')==1;src=src.replace('LK=I+"locked/"','LK=I+"locked_rehearsal2/"');D="../i2m/locked_rehearsal2/";os.makedirs(D)
json.dump(dict(runs=["p3_0","p3_1"],top=1),open(D+"spec.json","w"));sys.argv=["x","lock",D+"spec.json"];exec(src,globals())
a,b=np.load(D+"pred.npz"),np.load("../i2m/locked_rehearsal/pred.npz");print({k:bool(np.array_equal(a[k],b[k])) for k in b.files});print("REH2_END")
