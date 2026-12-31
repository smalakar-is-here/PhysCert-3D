"""uiu (~/physcert3d_paper2/xden): check of the corrected inner folds in l1_i2m.py.  python check_l1.py
1. with the old random folds krrg must equal mass2.krr; 2. no product group in two inner folds."""
import sys,numpy as np;src=open("l1_i2m.py").read();sys.argv=["x","none"];exec(src);ids,z,y,fo=sample(["p3_0"]);rg=np.random.default_rng(1);s=rg.permutation(len(ids))[:500];Z={k:v[s] for k,v in z.items()};Y=y[s];ds=np.array(["cat"]*500);tr,te=np.arange(400),np.arange(400,500)
h=np.full(500,-1);h[:400]=np.random.default_rng(0).permutation(400)%5
for n in ("answer+DimMix","answer+DimMix+image+words"):
    bl=CAND[n][0];p,q=M.krr(Z,Y,ds,tr,te,bl,inner=True);p2,q2,l=krrg(Z,Y,ds,tr,te,bl,h);print(n,"largest difference",np.abs(p-p2).max(),np.abs(q-q2).max(),"ridge",l)
J=np.array(json.load(open(I+"sample.json")));g=np.load(I+"groups.npz")["g"][[int(i[1:]) for i in ids]];print("groups in two folds",sum(len(set(fo[g==a]))>1 for a in set(g)),"of",len(set(g)))
