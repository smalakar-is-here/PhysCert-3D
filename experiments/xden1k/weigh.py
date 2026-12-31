"""H200: weight question to the frozen vision-language model (amendment X8).  Reads PRISM's ten renders, the photograph where there is one, and the metric size; never a label, name or file name.
 python weigh.py <model dir> <runs, e.g. 0,1,2,3> <xden dev|xden all|allsides|ycb> [limit]   -> weigh/<set>/<run>/<id>.npz (g: weight, low, high in grams; h: hidden states before the number) + <id>.txt   (resumable)
Run r: view set r%2, wording r//2."""
import ctypes;_l=ctypes.CDLL("libcuda.so.1");_l.cuInit(0);_l.cuDevicePrimaryCtxSetFlags_v2(0,4)
import os,sys,json,time,re;import numpy as np,torch;from PIL import Image
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GMEM",".45")));torch.set_grad_enabled(False);D="cuda";MD=sys.argv[1];RUN=[int(x) for x in sys.argv[2].split(",")];SET,_,PART=sys.argv[3].partition(" ");LIM=int(sys.argv[4]) if len(sys.argv)>4 else 10**9;VR="/dev/shm/pc3d_xden/views"+("" if SET=="xden" else "_"+SET)
ME=json.load(open("weigh_meta.json"))[SET];FO=json.load(open("object_folds.json"))["folds"][SET];IDS=sorted((i for i in ME if PART!="dev" or FO[i]<3),key=lambda i:(FO[i]>2,i));VS=[(0,3,5,8),(1,4,6,9)]
HD={1:"The first picture is a photograph of a real object, the other pictures are renders of its 3D scan",0:"The pictures are renders of the 3D scan of a real object"}
Q=["""{H} from different sides. The object measures {a:.1f} x {b:.1f} x {c:.1f} cm. The volume enclosed by its outer surface is {v:.0f} cm3, so it would weigh {v:.0f} g if it were filled with water throughout.
What does the real object weigh on a scale? First say what the object is (read any text on it), what it is made of, and whether it is solid, hollow, or filled. A scanned package may be full or empty. Then give your best estimate of the weight in grams, and a range that contains the true weight with 80 % probability.
Reply with one line of JSON and nothing else:
{{"object": "<up to 8 words>", "materials": "<up to 8 words>", "inside": "<solid, hollow or filled with what>", "low_g": <number>, "high_g": <number>, "weight_g": <number>}}""",
"""{H} from different sides. It measures {a:.1f} x {b:.1f} x {c:.1f} cm; the volume enclosed by its outer surface is {v:.0f} cm3.
Estimate its weight like an engineer: name the object, list its two to four main parts with the material and the weight of each part in grams (wall thickness times area times density for shells, and count hidden contents such as batteries, motors, liquid or food), then add them up. Check the sum against what products of this kind and size usually weigh and correct it if needed.
Reply with one line of JSON and nothing else:
{{"object": "<up to 8 words>", "parts": [["<part, material>", <grams>], ...], "sum_g": <number>, "usual_g": <number>, "weight_g": <number>}}"""]
from transformers import AutoProcessor,AutoModelForImageTextToText
pr=AutoProcessor.from_pretrained(MD);pr.tokenizer.padding_side="left";net=AutoModelForImageTextToText.from_pretrained(MD,device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa").eval();EM=net.get_input_embeddings();EM.weight.data=EM.weight.data.cpu();EM.forward=lambda i:torch.nn.functional.embedding(i.cpu(),EM.weight).to(D);torch.cuda.empty_cache();print("model",round(torch.cuda.memory_allocated()/1e9,2),"GB",flush=True)
HK={};LL=[m for n_,m in net.named_modules() if n_.endswith("language_model.layers")][0];LL[23].register_forward_hook(lambda m,i,r:HK.__setitem__("h",(r[0] if isinstance(r,tuple) else r)));BS=int(os.environ.get("BS","6"));SZ=336;t0=time.time()
def num(c,k):
    m=re.search(rf'"{k}"\s*:\s*"?(-?[\d.,]+)',c)
    try:return float(m.group(1).replace(",",""))
    except Exception:return np.nan
for r in RUN:
    O=f"weigh/{SET}/{r}";os.makedirs(O,exist_ok=True);ids=[i for i in IDS if not os.path.exists(f"{O}/{i}.npz")][:LIM];n=0
    for s in range(0,len(ids),BS):
        I=ids[s:s+BS];T=[];X=[]
        for i in I:
            im=[Image.open(f"{VR}/{i}/views/v{k:02d}.jpg").convert("RGB").resize((SZ,SZ),Image.LANCZOS) for k in VS[r%2]];ph=SET=="xden" and os.path.exists(f"photo/{i}.jpg")
            if ph: m=Image.open(f"photo/{i}.jpg");m.draft("RGB",(1200,1200));m=m.convert("RGB");m.thumbnail((448,448),Image.LANCZOS);im=[m]+im
            a,b,c=sorted(ME[i][:3],reverse=True);T.append(pr.apply_chat_template([{"role":"user","content":[{"type":"image"}]*len(im)+[{"type":"text","text":Q[r//2].format(H=HD[int(ph)],a=a,b=b,c=c,v=ME[i][3])}]}],tokenize=False,add_generation_prompt=True));X.append(im)
        b=pr(text=T,images=X,padding=True,return_tensors="pt").to(D);o=net.generate(**b,max_new_tokens=200,do_sample=False);L=b["input_ids"].shape[1];y=dict(b);y.pop("input_ids");y["attention_mask"]=(torch.cat([b["attention_mask"],(o[:,L:]!=pr.tokenizer.pad_token_id).long()],1));y1=net.model(input_ids=o,**y,use_cache=False).last_hidden_state
        for k,i in enumerate(I):
            tk=o[k,L:].tolist();st=[];c=""
            for t in tk: st.append(len(c));c=pr.tokenizer.decode(tk[:len(st)],skip_special_tokens=True)
            m=re.search(r'"weight_g"\s*:\s*',c);end=int((o[k,L:]!=pr.tokenizer.pad_token_id).sum())-1;p=max(j for j,u in enumerate(st) if u<m.end()) if m else end;h=torch.stack([HK["h"][k,L+p],y1[k,L+p],HK["h"][k,L:L+end].mean(0),HK["h"][k,L-1]]).half().cpu().numpy()
            np.savez(f"{O}/t{i}.npz",g=np.array([num(c,"weight_g"),num(c,"low_g"),num(c,"high_g"),num(c,"sum_g"),num(c,"usual_g")]),h=h);os.replace(f"{O}/t{i}.npz",f"{O}/{i}.npz");open(f"{O}/{i}.txt","w").write(c);n+=1
        if s%(BS*10)==0: print(SET,r,n,len(ids),round(time.time()-t0),"s",round(torch.cuda.max_memory_allocated()/1e9,1),"GB",c[:260].replace("\n"," "),flush=True)
print("WEIGH_DONE",SET,sys.argv[2],flush=True)
