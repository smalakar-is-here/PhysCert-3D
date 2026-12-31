"""uiu: DimMix on catalog photos and size boxes (PROTOCOL_I2M.md, part 1).  python l0_dimmix.py groups | fold <k 0-4 or 5 = all> <seeds>
Out-of-fold log mass for every catalog product (groups never split) and, from the nets trained on all products, the household photos. Same network, loss and schedule as stage 1 of dimmix.py. No household weight is read."""
import os,sys,re,json,time,numpy as np,pandas as pd;t0=time.time();S="../sota/";K=["siglip","clip","dino"];nrm=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
C=pd.read_pickle(S+"catalog500_clean.pkl").reset_index(drop=True);P={p:i for i,p in enumerate(open(S+"photo/paths.txt").read().split("\n"))};ix=C.path.map(P).values.astype(int)
def geom(e):
    e=np.maximum(np.sort(np.asarray(e,float),1),1e-3);E=e.sum(1);V,A=e.prod(1)*.5,1.5*(e[:,0]*e[:,1]+e[:,0]*e[:,2]+e[:,1]*e[:,2]);l=np.log;G=np.zeros((len(e),12));G[:,0],G[:,1],G[:,2],G[:,3]=l(V/E**3*27),l(A/E**2*4.5),l(e[:,0]/e[:,2]),l(e[:,1]/e[:,2]);return np.c_[l(V),l(A),l(E)],G
if sys.argv[1]=="groups":
    from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components
    D=nrm(np.load(S+"photo/dino.npy").astype(np.float32))[ix];D=np.nan_to_num(D);n=len(C);a,b=[],[]
    for j in range(0,n,2000): r,c=np.nonzero(D[j:j+2000]@D.T>=.95);a.append(r+j);b.append(c)
    key=lambda s:s.fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]","",regex=True);br=key(C.brand)
    for k in (br+"|"+key(C.title).str[:28],br+"|m|"+key(C.mname),C.path.astype(str)):
        bad=k.str.endswith("|m|").values;f=pd.factorize(k)[0];first={};r=[(first.setdefault(v,i),i) for i,v in enumerate(f) if not bad[i]];r=np.array(r);a.append(r[:,0]);b.append(r[:,1])
    a,b=np.concatenate(a),np.concatenate(b);g=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)),directed=False)[1];sz=np.bincount(g);u=np.random.default_rng(0).permutation(len(sz));order=u[np.argsort(-sz[u],kind="stable")];load=np.zeros(5);fo=np.zeros(len(sz),int)
    for q in order: k=int(np.argmin(load));fo[q]=k;load[k]+=sz[q]
    np.savez("groups.npz",g=g,fold=fo[g]);print("groups",len(sz),"largest",np.sort(sz)[::-1][:5],"fold sizes",load,round(time.time()-t0),"s");sys.exit()
import torch;N=torch.nn;torch.set_num_threads(int(os.environ.get("NT","2")))
k,SEEDS=int(sys.argv[2]),int(sys.argv[3]);fo=np.load("groups.npz")["fold"];X=np.concatenate([nrm(np.load(S+f"photo/{q}.npy")[ix].astype(np.float32)) for q in K],-1);X=np.nan_to_num(X);m,g=geom(C[["s1","s2","s3"]].values);y=np.log(C.kg.values)
src=open(S+"dimmix.py").read();src=src[src.index("class Net"):src.index("T = lambda a")];dev_="cpu";exec(src)          # network and training loop of dimmix.py, unchanged
tr=np.nonzero(fo!=k)[0];te=np.nonzero(fo==k)[0];mu,sd=g[tr,:4].mean(0),g[tr,:4].std(0)+1e-6;z=lambda a:np.c_[np.clip((a[:,:4]-mu)/sd,-5,5),np.zeros((len(a),8))];T=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32);L=[(X[te],m[te],g[te])]
if k==5:
    H=np.load("emb_h.npz");cm=np.array([json.load(open(f"pics/p/{i}/meta.json"))["cm"] for i in H["ids"]])/100;L=[(np.concatenate([nrm(H[q].astype(np.float32)) for q in K],-1),*geom(cm))]
out=[]
for s in range(SEEDS):
    torch.manual_seed(s);net=Net(X.shape[1],12,"dimmix");fit(net,T(X[tr])[:,None],T(m[tr]),T(z(g[tr])),T(y[tr]),12,1.5e-3,seed=s)
    with torch.inference_mode(): out.append(net(T(L[0][0])[:,None],T(L[0][1]),T(z(L[0][2])))[0].numpy())
    print("fold",k,"seed",s,"ALDE %.4f"%np.abs(np.mean(out,0)-y[te]).mean() if k<5 else "household done",round(time.time()-t0),"s",flush=True)
np.savez(f"l0_{k}.npz",idx=te if k<5 else np.arange(len(out[0])),p=np.mean(out,0),ids=[] if k<5 else H["ids"]);print("L0_END",k)
