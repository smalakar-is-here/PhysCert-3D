"""uiu: closed-form density model fitted on first moments ('integral ridge').  rho(x) = 1 + w.phi(x) with phi centred per object, so the offset of the centre of mass from the centre of volume is LINEAR in w:
 d = sum_x (x-c) w.phi(x) / N.  phi: voxel features (linear) and random Fourier features per feature group.
 python momreg.py mom <shard> <n>   -> mm/<id>.npy (3 x F, % of the diagonal)
 python momreg.py eval [tree:e1 ...]   development, three folds, ridge strengths chosen inside the training folds"""
import sys,os,glob,json,numpy as np
S=glob.glob("prism_ref/PRISM-*")[0];G=[("geom",0,32),("desc",32,42),("mat",42,46),("lift",46,110),("dlift",110,174),("hid",174,206),("vol",206,238)];NR=384
if __name__=="__main__" and sys.argv[1]=="mom":
    sys.path.insert(0,S);from prism.preprocessing.voxelize import load_grid;from scipy import ndimage
    FO=json.load(open(S+"/configs/splits/object_folds.json"))["folds"]["xden"];a,b=map(int,sys.argv[2:4]);os.makedirs("mm",exist_ok=True);dev=sorted((i for i in FO if FO[i]<3),key=int)
    if not os.path.exists("mm_stat.npz"):
        X=np.concatenate([np.load(f"ef/{i}.npy",mmap_mode="r")[::97] for i in dev]).astype(np.float32);np.savez(f"mm_stat{a}.npz",m=X.mean(0),s=X.std(0)+1e-6);os.replace(f"mm_stat{a}.npz","mm_stat.npz")
    z=np.load("mm_stat.npz");mu,sd=z["m"],z["s"];r=np.random.default_rng(0);B=[]
    for n,l,h in G:
        if n in("desc","dlift"): continue
        for sc in (.5,1.):                                        # two length scales per group
            B.append((l,h,r.normal(size=(h-l,NR)).astype(np.float32)*sc/np.sqrt(h-l),r.uniform(0,2*np.pi,NR).astype(np.float32)))
    B.append((0,238,r.normal(size=(238,2*NR)).astype(np.float32)*1./np.sqrt(238),r.uniform(0,2*np.pi,2*NR).astype(np.float32)))
    for i in sorted(FO,key=lambda i:(FO[i]>2,int(i)))[a::b]:
        if os.path.exists(f"mm/{i}.npy"): continue
        g=load_grid(f"root/processed/xden/{i}/grid.npz");w=np.flatnonzero(ndimage.binary_fill_holes(g["solid"]));x=np.stack(np.unravel_index(w,(64,)*3),1).astype(np.float32);x-=x.mean(0);x*=float(g["pitch"])/np.linalg.norm(g["extents"])*100;f=((np.load(f"ef/{i}.npy").astype(np.float32)-mu)/sd).clip(-6,6);M=[x.T@f/len(w)]
        for l,h,W,p in B: M.append(x.T@np.cos(f[:,l:h]@W+p)/len(w)*np.sqrt(2/W.shape[1]))
        np.save(f"mm/{i}.npy",np.concatenate(M,1).astype(np.float32))                      # x is centred, so centring phi per object is not needed
    print("MOM_DONE",a)
