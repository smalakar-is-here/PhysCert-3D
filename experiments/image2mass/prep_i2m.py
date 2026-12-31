"""uiu: pictures and sizes for the image2mass Household test (PROTOCOL_I2M.md).  python prep_i2m.py   (run in ~/physcert3d_paper2/i2m with sota/ next to it)
Catalog sample: products up to 60 cm and 7 kg, at most 8 per product type, seed 0; original photo on a white square of 448 px. Household photos the same way. meta.json holds an anonymous id and the size in cm only.
The weight spreadsheet of the household set is not touched."""
import os,io,re,json,tarfile,urllib.request as u;import numpy as np,pandas as pd;from PIL import Image;from concurrent.futures import ThreadPoolExecutor
S="../sota/";A="https://amazon-berkeley-objects.s3.amazonaws.com/images/original/";G="https://raw.githubusercontent.com/tstandley/image2mass/master/"
def get(x):
    for k in range(5):
        try: return u.urlopen(u.Request(x,headers={"User-Agent":"Mozilla/5.0"}),timeout=60).read()
        except Exception as e: er=e
    raise er
def save(b,d,cm,i,s):
    a=Image.open(io.BytesIO(b));a=a.convert("RGBA") if a.mode in("P","LA","RGBA") else a.convert("RGB")
    if a.mode=="RGBA": q=Image.new("RGB",a.size,(255,255,255));q.paste(a,mask=a.split()[3]);a=q
    x=np.asarray(a.convert("L"));m=x<250;r,c=np.nonzero(m);a=a.crop((c.min(),r.min(),c.max()+1,r.max()+1)) if len(r)>50 else a;n=int(max(a.size)*1.06);q=Image.new("RGB",(n,n),(255,255,255));q.paste(a,((n-a.width)//2,(n-a.height)//2));os.makedirs(d,exist_ok=True);q.resize((448,448),Image.LANCZOS).save(d+"/v0.jpg",quality=92);json.dump(dict(id=i,set=s,cm=[round(float(v),1) for v in cm]),open(d+"/meta.json","w"))
C=pd.read_pickle(S+"catalog500_clean.pkl").reset_index(drop=True);s=np.sort(C[["s1","s2","s3"]].values.astype(float),1)[:,::-1]
ok=(s[:,0]<=.6)&(s[:,0]>=.02)&(s[:,2]>0)&(C.kg.values<=7)&(C.kg.values>=.004);D=C[ok].sample(frac=1,random_state=0).groupby("ptype",sort=False).head(8);D=D.drop_duplicates("path");json.dump([int(i) for i in D.index],open("sample.json","w"));print("catalog sample",len(D),D.ptype.nunique(),flush=True)
def cat(i):
    d=f"pics/p/c{i}"
    if os.path.exists(d+"/meta.json"): return 0
    try: save(get(A+C.path[i]),d,s[i]*100,f"c{i}","cat");return 0
    except Exception as e: return repr(e)[:100]
p=get(G+"predictions.txt").decode();open("predictions.txt","w").write(p);Z={n:(float(a)*2.54,float(b)*2.54,float(c)*2.54) for n,k,a,b,c in re.findall(r"predict_mass.py test_set_images/(\S+?)_(\d+)\.jpg ([\d.]+) ([\d.]+) ([\d.]+)",p)}
T=[x["path"].split("/")[1] for x in json.loads(get("https://api.github.com/repos/tstandley/image2mass/git/trees/master?recursive=1"))["tree"] if x["path"].startswith("test_set_images/")];T=sorted(T);names=sorted(Z);M={}
for f in T: n=re.sub(r"_\d+\.\w+$","",f);M[f]=f"h{names.index(n):02d}_{len([1 for g in M if g.startswith(n+'_')])}"
json.dump(M,open("house_ids.json","w"),indent=0)
def hou(f):
    d="pics/p/"+M[f]
    if os.path.exists(d+"/meta.json"): return 0
    try: save(get(G+"test_set_images/"+f),d,sorted(Z[re.sub(r"_\d+\.\w+$","",f)])[::-1],M[f],"house");return 0
    except Exception as e: return repr(e)[:100]
with ThreadPoolExecutor(12) as X: r=list(X.map(hou,T));print("household",len(r),[e for e in r if e][:3],flush=True);r=list(X.map(cat,list(D.index)));print("catalog",len(r),"failed",sum(bool(e) for e in r),[e for e in r if e][:3],flush=True)
with tarfile.open("pics_p.tar","w") as t: t.add("pics/p",arcname="p")
print("PREP_END",os.path.getsize("pics_p.tar"))
