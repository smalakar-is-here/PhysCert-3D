"""H200, both tracks: where does the object balance along its vertical axis?  Frozen vision-language model (amendment X6), exterior photo and renders only.
 python ask_bal.py <model dir> [limit]  -> bal/<id>.npz (answers, log-odds, hidden states), bal/<id>.txt   (resumable, batched)"""
import ctypes;_l=ctypes.CDLL("libcuda.so.1");_l.cuInit(0);_l.cuDevicePrimaryCtxSetFlags_v2(0,4)
import os,sys,io,json,time,math,re;import numpy as np,torch;from PIL import Image,ImageDraw,ImageFont;from scipy import ndimage
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".42")));torch.set_grad_enabled(False);D="cuda";MD=sys.argv[1];LIM=int(sys.argv[2]) if len(sys.argv)>2 else 10**9;OUT=os.environ.get("ASK_OUT","bal");os.makedirs(OUT,exist_ok=True)
FOC=1/math.tan(math.radians(20));Y2Z=np.array([[1,0,0],[0,0,-1],[0,1,0.]]);FT=ImageFont.load_default(17);SZ=336
def pics(i):
    with np.load(f"obj/{i}/grid.npz") as z:g={k:z[k] for k in ("origin","pitch","extents","solid")}
    S=ndimage.binary_fill_holes(g["solid"]);w=np.flatnonzero(S);x=np.stack(np.unravel_index(w,(64,)*3),1)+.5;lo,hi=x.min(0)-.5,x.max(0)+.5;cv=float((x[:,1].mean()-lo[1])/(hi[1]-lo[1])*100)
    with np.load(f"v40/{i}.npz") as z:v={k:z[k] for k in z.files}
    M=v["c2w"];f=M[:,:3,2];el=np.abs(f[:,2]);a=int(el.argmin());c=np.abs(f[:,0]*f[a,0]+f[:,1]*f[a,1])/np.maximum(np.linalg.norm(f[:,:2],axis=1)*np.linalg.norm(f[a,:2]),1e-6)+1.5*el;c[a]=9;V=[a,int(c.argmin())]
    cen=g["origin"]+float(g["pitch"])*32;e=float(g["extents"].max());mid=(lo+hi)/2;P=np.stack([np.r_[mid[0],lo[1]+(hi[1]-lo[1])*t/10,mid[2]] for t in range(11)]);P=((g["origin"]+P*float(g["pitch"])-cen)/e)@Y2Z.T;O=[]
    if os.path.exists(f"photo/{i}.jpg"): m=Image.open(f"photo/{i}.jpg");m.draft("RGB",(1200,1200));m=m.convert("RGB");m.thumbnail((SZ,SZ),Image.LANCZOS);O.append(m)
    for k in V:
        im=np.asarray(Image.open(io.BytesIO(v["jpg"][v["off"][k]:v["off"][k+1]].tobytes())).convert("RGB")).copy();al=np.unpackbits(v["alpha"][k])[:518*518].reshape(518,518).astype(bool);im[~al]=255;q=(P-M[k][:3,3])@M[k][:3,:3];yy=(1-FOC*q[:,1]/-q[:,2])/2*518
        B=Image.new("RGB",(568,538),(255,255,255));B.paste(Image.fromarray(im),(50,10));d=ImageDraw.Draw(B)
        for t in range(11): y=yy[t]+10;d.line([(36,y),(50 if t%5 else 568,y)],fill=(150,150,150) if t%5 else (90,90,90),width=1);d.text((32,y),str(t*10),fill=(0,0,0),font=FT,anchor="rm")
        O.append(B.resize((int(SZ*568/538),SZ),Image.LANCZOS))
    return O,cv,np.sort(g["extents"])[::-1]*100,float((hi[1]-lo[1])*g["pitch"]*100)
Q1="""{H} The other two pictures are upright renders of it with a height scale from 0 (bottom) to 100 (top). It measures {a:.1f} x {b:.1f} x {c:.1f} cm and stands {h:.1f} cm high in these pictures. The centre of its volume is at height {v:.0f}.
Work out what it is and what is hidden inside: air, batteries, a motor, a liquid, food, a metal core, solid material. Then estimate at what height its centre of mass is, that is, where it would balance if it were laid on its side across a finger. The centre of mass is above {v:.0f} if the upper part has the denser contents and below {v:.0f} if the lower part has.
Reply with one line of JSON and nothing else:
{{"object": "<up to 6 words>", "upper_part": "<materials and contents, up to 12 words>", "lower_part": "<materials and contents, up to 12 words>", "density_upper": <g/cm3 of the upper half including empty space>, "density_lower": <g/cm3 of the lower half including empty space>, "centre_of_mass_height": <0 to 100>}}"""
Q2="Which half has the higher average density (mass divided by enclosed volume, hidden contents and empty space included)? A: the {0} half. B: the {1} half. Answer with one letter."
from transformers import AutoProcessor,AutoModelForImageTextToText
pr=AutoProcessor.from_pretrained(MD);pr.tokenizer.padding_side="left";net=AutoModelForImageTextToText.from_pretrained(MD,device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa").eval();EM=net.get_input_embeddings();EM.weight.data=EM.weight.data.cpu();EM.forward=lambda i:torch.nn.functional.embedding(i.cpu(),EM.weight).to(D);torch.cuda.empty_cache();print("model",round(torch.cuda.memory_allocated()/1e9,2),"GB",flush=True)
HK={};LL=[m for n_,m in net.named_modules() if n_.endswith("language_model.layers")][0];LL[23].register_forward_hook(lambda m,i,r:HK.__setitem__("h",(r[0] if isinstance(r,tuple) else r)))      # hidden state after layer 24 only
LAY=24;TA,TB=(pr.tokenizer.encode(x,add_special_tokens=False)[0] for x in "AB");FO=json.load(open("object_folds.json"))["folds"]["xden"];ids=[i for i in sorted(FO,key=lambda i:(FO[i]>2,int(i))) if not os.path.exists(f"{OUT}/{i}.npz")][:LIM];BS=int(os.environ.get("BS","6"));t0=time.time();n=0
def num(t):
    try:return float(t)
    except Exception:return np.nan
def run(T,X): return pr(text=T,images=X,padding=True,return_tensors="pt").to(D)
for s in range(0,len(ids),BS):
    I=ids[s:s+BS];Z=[pics(i) for i in I];M=[]
    for (im,cv,z,h) in Z: M.append([{"role":"user","content":[{"type":"image"}]*len(im)+[{"type":"text","text":Q1.format(H="The first picture is a photograph of a real object." if len(im)==3 else "This is a real object.",a=z[0],b=z[1],c=z[2],h=h,v=cv)}]}])
    if n==0: [m.save(f"{OUT}/demo_{k}.png") for k,m in enumerate(Z[0][0])]
    b=run([pr.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in M],[z[0] for z in Z]);o=net.generate(**b,max_new_tokens=150,do_sample=False);c=pr.batch_decode(o[:,b["input_ids"].shape[1]:],skip_special_tokens=True);LO=[];HH=[]
    for u in (("upper","lower"),("lower","upper")):                # both orders, so that a preference for a letter cancels
        T=[pr.apply_chat_template(m+[{"role":"assistant","content":[{"type":"text","text":t}]},{"role":"user","content":[{"type":"text","text":Q2.format(*u)}]}],tokenize=False,add_generation_prompt=True) for m,t in zip(M,c)];q=run(T,[z[0] for z in Z]);r=net.model(**q,use_cache=False).last_hidden_state
        l=net.lm_head(r[:,-1]).float();l=l.log_softmax(-1);LO.append((l[:,TA]-l[:,TB])*(1 if u[0]=="upper" else -1));HH.append(torch.stack([HK['h'][:,-1],r[:,-1]],1).float())
    LO=torch.stack(LO,1).cpu().numpy();HH=torch.stack(HH,1).half().cpu().numpy()
    for k,i in enumerate(I):
        a=[num((re.search(rf'"{x}"\s*:\s*"?(-?[\d.]+)',c[k]) or [0,"nan"])[1]) for x in ("density_upper","density_lower","centre_of_mass_height")];np.savez(f"{OUT}/t{i}.npz",a=np.array(a),cv=Z[k][1],lo=LO[k],h=HH[k]);os.replace(f"{OUT}/t{i}.npz",f"{OUT}/{i}.npz");open(f"{OUT}/{i}.txt","w").write(c[k]);n+=1
    if s%(BS*10)==0: print(n,len(ids),round(time.time()-t0),"s",round(torch.cuda.max_memory_allocated()/1e9,1),"GB",LO[-1],round(Z[-1][1]),c[-1][:400],flush=True)
print("BAL_DONE",n,flush=True)
