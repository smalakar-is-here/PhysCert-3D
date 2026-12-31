"""H200, both tracks: region densities from a frozen vision-language model (amendment X5). Reads renders and exterior voxels only, never a label.
 python ask40.py <model dir> [limit] [K]  -> ask/<id>.npz (region of every exterior voxel, answers, hidden states) and ask/<id>.txt   (resumable, batched)"""
import ctypes;_l=ctypes.CDLL("libcuda.so.1");_l.cuInit(0);_l.cuDevicePrimaryCtxSetFlags_v2(0,4)
import os,sys,io,json,time,math,re;import numpy as np,torch,torch.nn.functional as F;from PIL import Image,ImageDraw,ImageFont;from scipy import ndimage
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".42")));torch.set_grad_enabled(False);D="cuda";MD=sys.argv[1];LIM=int(sys.argv[2]) if len(sys.argv)>2 else 10**9;K=int(sys.argv[3]) if len(sys.argv)>3 else 6;OUT=os.environ.get("ASK_OUT","ask");os.makedirs(OUT,exist_ok=True)
FOC=1/math.tan(math.radians(20));Y2Z=np.array([[1,0,0],[0,0,-1],[0,1,0.]]);COL=np.array([[230,25,75],[60,180,75],[0,130,200],[255,225,25],[245,130,48],[145,30,180],[70,240,240],[240,50,230]],np.float32);NAME=["red","green","blue","yellow","orange","purple","cyan","magenta"];SZ=336
def regions(i):
    with np.load(f"obj/{i}/grid.npz") as z:g={k:z[k] for k in ("origin","pitch","extents")}
    with np.load(f"f40/{i}.npz") as z:e,l,nv=z["e"],z["lift"].astype(np.float32),z["nvis"]
    x=np.stack(np.unravel_index(e,(64,)*3),1)+.5;y=(x-x.mean(0))/np.sqrt(((x-x.mean(0))**2).sum(1).mean());l=l-l.mean(0);l=l/(np.sqrt((l**2).sum(1).mean())+1e-6);f=torch.tensor(np.c_[l,1.2*y],device=D,dtype=torch.float32);n=len(f);G=torch.Generator(D).manual_seed(0);best=None
    for t in range(4):                                             # k-means with k-means++ seeding, 4 restarts
        c=f[torch.randint(n,(1,),generator=G,device=D)]
        for _ in range(K-1): d=torch.cdist(f,c).min(1)[0]**2;c=torch.cat([c,f[torch.multinomial(d+1e-9,1,generator=G)]])
        for _ in range(25): a=torch.cdist(f,c).argmin(1);m=F.one_hot(a,K).float();c=torch.where(m.sum(0)[:,None]>0,m.T@f/m.sum(0).clamp_min(1)[:,None],c)
        s=float((torch.cdist(f,c).min(1)[0]**2).sum());best=(s,a) if best is None or s<best[0] else best
    a=best[1].cpu().numpy();N=np.bincount(a,minlength=K);ce=np.stack([np.bincount(a,x[:,j],K)/np.maximum(N,1) for j in range(3)],1)
    for r in np.flatnonzero(N<.02*n):                               # very small regions join the nearest one
        o=np.flatnonzero(N>=.02*n);a[a==r]=o[np.argmin(((ce[o]-ce[r])**2).sum(1))]
    _,a=np.unique(a,return_inverse=True);return g,e,x,a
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
Q="""{H} The next three pictures are renders of it from three sides, and the last three are the same renders with its surface divided into {R} numbered coloured regions ({N}). The object measures {a:.1f} x {b:.1f} x {c:.1f} cm.
First work out what the object is. Then, for each numbered region, imagine that this part is cut off the object: say what the part is and what it is made of, and give its density in g/cm3, which is the weight of the part divided by the part's own outer volume. Count hidden contents (batteries, motor, metal core, liquid, food) and cavities inside the part, but never the air around it.
Typical values: solid steel 7.8, brass 8.5, aluminium 2.7, glass 2.5, ceramic 2.4, stone 2.6, battery 2.5, solid plastic 1.1, rubber 1.2, water 1.0, solid wood 0.6, paper or cardboard 0.7, tightly packed fabric 0.4, foam 0.05, hollow plastic shell 0.3, hollow metal shell 1.0.
Reply with one line of JSON and nothing else:
{{"object": "<up to 6 words>", "hollow": <0 solid to 1 empty shell>, "regions": {{{E}}}}}"""
from transformers import AutoProcessor,AutoModelForImageTextToText
pr=AutoProcessor.from_pretrained(MD);pr.tokenizer.padding_side="left";net=AutoModelForImageTextToText.from_pretrained(MD,device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa").eval();EM=net.get_input_embeddings();EM.weight.data=EM.weight.data.cpu();EM.forward=lambda i:torch.nn.functional.embedding(i.cpu(),EM.weight).to(D);torch.cuda.empty_cache();print("model",round(torch.cuda.memory_allocated()/1e9,2),"GB",flush=True);LAY=24;HK={};LL=[m for n_,m in net.named_modules() if n_.endswith("language_model.layers")][0];LL[LAY-1].register_forward_hook(lambda m,i,r:HK.__setitem__("h",(r[0] if isinstance(r,tuple) else r)))
FO=json.load(open("object_folds.json"))["folds"]["xden"];ids=[i for i in sorted(FO,key=lambda i:(FO[i]>2,int(i))) if not os.path.exists(f"{OUT}/{i}.npz")][:LIM];BS=int(os.environ.get("BS","6"));t0=time.time();n=0
def num(t): 
    try:return float(t)
    except Exception:return np.nan
for s in range(0,len(ids),BS):
    I=ids[s:s+BS];T=[];X=[];G=[]
    for i in I:
        g,e,x,a=regions(i);R=int(a.max())+1;im=pictures(i,g,x,a);z=np.sort(g["extents"])[::-1]*100;q=Q.format(R=R,N=", ".join(f"{r+1} {NAME[r]}" for r in range(R)),a=z[0],b=z[1],c=z[2],E=", ".join(f'"{r+1}": ["<part and material, up to 6 words>", <g/cm3>]' for r in range(R)),H="The first picture is a photograph of a real object." if len(im)==7 else "The pictures show a real object.")
        T.append(pr.apply_chat_template([{"role":"user","content":[{"type":"image"}]*len(im)+[{"type":"text","text":q}]}],tokenize=False,add_generation_prompt=True));X.append(im);G.append((e,a,R))
        if n==0 and s==0 and i==I[0]: [m.save(f"{OUT}/demo_{k}.png") for k,m in enumerate(im)]
    b=pr(text=T,images=X,padding=True,return_tensors="pt").to(D);o=net.generate(**b,max_new_tokens=220,do_sample=False);L=b["input_ids"].shape[1]
    y=dict(b);y.pop("input_ids");y["attention_mask"]=(torch.cat([b["attention_mask"],(o[:,L:]!=pr.tokenizer.pad_token_id).long()],1));y1=net.model(input_ids=o,**y,use_cache=False).last_hidden_state;hs={LAY:HK['h'],1:y1}
    for k,i in enumerate(I):
        tk=o[k,L:].tolist();e,a,R=G[k];st=[];c=""
        for t in tk: st.append(len(c));c=pr.tokenizer.decode(tk[:len(st)],skip_special_tokens=True)
        c=pr.tokenizer.decode(tk,skip_special_tokens=True);m=re.search(r'"regions"\s*:\s*\{',c);p0=m.end() if m else len(c);d=np.full(R,np.nan);pos=np.full(R,-1)
        for w in re.finditer(r'"(\d+)"\s*:\s*\[\s*"[^"]*"\s*,\s*"?(-?[\d.]+)',c[p0:]):
            r=int(w.group(1))-1
            if 0<=r<R: d[r]=num(w.group(2));cp=p0+w.end()-1;pos[r]=max(j for j,u in enumerate(st) if u<=cp)
        gv=[num((re.search(rf'"{x}"\s*:\s*"?(-?[\d.]+)',c) or [0,"nan"])[1]) for x in ("hollow","mean_density")];end=int((o[k,L:]!=pr.tokenizer.pad_token_id).sum())-1;pick=[p if p>=0 else end for p in pos]
        H=torch.stack([hs[l][k,L+np.array(pick)] for l in (LAY,1)],1).float();HG=torch.stack([hs[l][k,L-1] for l in (LAY,1)]+[hs[LAY][k,L:L+end].mean(0)]).float();ans=(o[k,L:L+end+1])
        np.savez(f"{OUT}/t{i}.npz",e=e,a=a.astype(np.uint8),d=d,g=np.array(gv),h=H.half().cpu().numpy(),hg=HG.half().cpu().numpy());os.replace(f"{OUT}/t{i}.npz",f"{OUT}/{i}.npz");open(f"{OUT}/{i}.txt","w").write(c);n+=1
    if s%(BS*10)==0: print(n,len(ids),round(time.time()-t0),"s",round(torch.cuda.max_memory_allocated()/1e9,1),"GB",c[:300].replace("\n"," "),flush=True)
print("ASK_DONE",n,flush=True)
