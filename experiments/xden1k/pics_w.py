"""uiu: weight-question pictures (384 px) of the two weighed sets from PRISM's renders -> recv/pics_ww.tar   (no label is read)"""
import os,json,tarfile;from PIL import Image;from concurrent.futures import ProcessPoolExecutor
M=json.load(open("weigh_meta.json"));P="picsw/w"
def f(a):
    s,i=a;o=f"{P}/{s}_{i}";os.makedirs(o,exist_ok=True)
    for k in range(10): Image.open(f"root/processed/{s}/{i}/views/v{k:02d}.jpg").convert("RGB").resize((384,384),Image.LANCZOS).save(f"{o}/v{k}.jpg",quality=92)
    json.dump(dict(id=i,set=s,cm=M[s][i][:3],vol=M[s][i][3]),open(o+"/meta.json","w"))
if __name__=="__main__":
    J=[(s,i) for s in ("allsides","ycb") for i in M[s]]
    with ProcessPoolExecutor(6) as ex: list(ex.map(f,J))
    with tarfile.open("recv/pics_ww.tar","w") as t: t.add("picsw/w",arcname="w")
    print("PICS",len(J),os.path.getsize("recv/pics_ww.tar"))
