import json,os,sys,numpy as np
D="data/dataset/";m=json.load(open("data/metadata.json")) if os.path.exists("data/metadata.json") else None
if m is not None:
    print(type(m),len(m)); k=list(m)[:3]; print(k if isinstance(m,list) else {i:m[i] for i in k})
print(open("data/README.md").read()[-2500:])
for i in ("0","1","10"):
    print("==",i,os.listdir(D+i)); print(open(D+i+"/part_lac_density.json").read()[:700])
    b=open(D+i+"/dense_pc.ply","rb").read(); h=b[:b.index(b"end_header")+11]; print(h.decode()); print(len(b)-len(h))
