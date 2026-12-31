"""H200, CPU only: the pictures of the region question (same regions as in ask/, 384 px) and of the weight question as JPEG files for a larger vision-language model on Kaggle.  No label is read.
 python pics.py region <shard> <n>    -> /dev/shm/pc3d_xden/pics/r/<id>/{p,a0..a2,b0..b2}.jpg + meta.json line
 python pics.py weigh <set>           -> /dev/shm/pc3d_xden/pics/w/<set>_<id>/{p,v0..v9}.jpg"""
import os,sys,io,json,math;import numpy as np;from PIL import Image,ImageDraw,ImageFont;from scipy import ndimage
FOC=1/math.tan(math.radians(20));Y2Z=np.array([[1,0,0],[0,0,-1],[0,1,0.]]);COL=np.array([[230,25,75],[60,180,75],[0,130,200],[255,225,25],[245,130,48],[145,30,180],[70,240,240],[240,50,230]],np.float32);SZ=384;P0="/dev/shm/pc3d_xden/pics"
FT=ImageFont.load_default(28)
def pictures(i,g,x,a):
    with np.load(f"v40/{i}.npz") as z:v={k:z[k] for k in z.files}
    R=a.max()+1;cen=g["origin"]+float(g["pitch"])*32;P=((g["origin"]+x*float(g["pitch"])-cen)/float(g["extents"].max()))@Y2Z.T;M=v["c2w"];lab=[]
    for m in M:                                                    # region map of every view: nearest exterior voxel at 96 x 96
        q=(P-m[:3,3])@m[:3,:3];z=-q[:,2];u=((FOC*q[:,0]/z+1)*48).astype(int).clip(0,95);w=((1-FOC*q[:,1]/z)*48).astype(int).clip(0,95);o=np.argsort(-z);L=np.full((96,96),-1);dz=np.full((96,96),9.);
        for du in (0,1):
            for dw in (0,1): np.minimum.at(dz,((w+dw).clip(0,95),(u+du).clip(0,95)),z)
        for du in (0,1):
            for dw in (0,1): W,U=(w+dw).clip(0,95),(u+du).clip(0,95);k=z<=dz[W,U]+1e-9;L[W[k],U[k]]=a[k]
        lab.append(L)
    ar=np.stack([np.bincount(L[L>=0],minlength=R) for L in lab]).astype(float);ar/=np.maximum(ar.max(0),1);S=[]
    f=M[:,:3,2]
    for _ in range(3):                                             # three views that together show every region well, from different sides
        c=ar[S].max(0) if S else np.zeros(R);s=np.maximum(ar,c).mean(1)-(.25*(f@f[S].T).max(1) if S else 0);s[S]=-9;S.append(int(s.argmax()))
    A=[];B=[]
    for k in S:
        im=Image.open(io.BytesIO(v["jpg"][v["off"][k]:v["off"][k+1]].tobytes())).convert("RGB");al=np.unpackbits(v["alpha"][k])[:518*518].reshape(518,518).astype(bool);p=np.asarray(im).astype(np.float32);p[~al]=255
        L=lab[k];_,ix=ndimage.distance_transform_edt(L<0,return_indices=True);L=L[tuple(ix)];L=np.asarray(Image.fromarray(L.astype(np.uint8)).resize((518,518),Image.NEAREST));A.append(Image.fromarray(p.astype(np.uint8)).resize((SZ,SZ),Image.LANCZOS))
        q=np.where(al[...,None],.5*p+.5*COL[L],255);b=Image.fromarray(q.astype(np.uint8)).resize((SZ,SZ),Image.LANCZOS);d=ImageDraw.Draw(b)
        for r in range(R):
            h=(L==r)&al
            if h.sum()<150: continue
            t=ndimage.distance_transform_edt(np.pad(h,1))[1:-1,1:-1];yy,xx=np.unravel_index(t.argmax(),t.shape);d.text((xx*SZ/518,yy*SZ/518),str(r+1),fill=(0,0,0),font=FT,anchor="mm",stroke_width=3,stroke_fill=(255,255,255))
        B.append(b)
    O=[]
    if os.path.exists(f"photo/{i}.jpg"): m=Image.open(f"photo/{i}.jpg");m.draft("RGB",(1200,1200));m=m.convert("RGB");m.thumbnail((SZ,SZ),Image.LANCZOS);O.append(m)
    return O+A+B

def photo(i,o):
    if os.path.exists(f"photo/{i}.jpg"): m=Image.open(f"photo/{i}.jpg");m.draft("RGB",(1200,1200));m=m.convert("RGB");m.thumbnail((448,448),Image.LANCZOS);m.save(o+"/p.jpg",quality=92)
if sys.argv[1]=="region":
    a_,n_=map(int,sys.argv[2:4]);ids=sorted((x[:-4] for x in os.listdir("ask") if x.endswith(".npz")),key=int)[a_::n_]
    for k,i in enumerate(ids):
        o=f"{P0}/r/{i}"
        if os.path.exists(o+"/meta.json"): continue
        os.makedirs(o,exist_ok=True)
        with np.load(f"obj/{i}/grid.npz") as z:g={q:z[q] for q in ("origin","pitch","extents")}
        with np.load(f"ask/{i}.npz") as z:e,a=z["e"],z["a"].astype(int)
        x=np.stack(np.unravel_index(e,(64,)*3),1)+.5;im=pictures(i,g,x,a);im=im[-6:];photo(i,o)
        for q,t in enumerate(im): t.save(f"{o}/{'ab'[q//3]}{q%3}.jpg",quality=92)
        json.dump(dict(id=i,R=int(a.max())+1,cm=[round(float(v)*100,2) for v in sorted(g["extents"],reverse=True)]),open(o+"/meta.json","w"))
        if k%50==0: print(k,len(ids),flush=True)
else:
    s=sys.argv[2];V="/dev/shm/pc3d_xden/views"+("" if s=="xden" else "_"+s);M=json.load(open("weigh_meta.json"))[s]
    for i in sorted(M):
        o=f"{P0}/w/{s}_{i}"
        if os.path.exists(o+"/meta.json"): continue
        os.makedirs(o,exist_ok=True)
        if s=="xden": photo(i,o)
        for k in range(10): Image.open(f"{V}/{i}/views/v{k:02d}.jpg").convert("RGB").resize((SZ,SZ),Image.LANCZOS).save(f"{o}/v{k}.jpg",quality=92)
        json.dump(dict(id=i,set=s,cm=M[i][:3],vol=M[i][3]),open(o+"/meta.json","w"))
print("PICS_DONE",sys.argv[1:],flush=True)
