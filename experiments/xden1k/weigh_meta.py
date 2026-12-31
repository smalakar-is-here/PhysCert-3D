"""uiu: metric size (cm) and enclosed volume (cm3) per object from PRISM's voxel grids -> weigh_meta.json (no label is read)"""
import os,sys,glob,json,numpy as np;from scipy import ndimage
S=glob.glob("prism_ref/PRISM-*")[0];sys.path.insert(0,S);from prism.preprocessing.voxelize import load_grid
F=json.load(open(S+"/configs/splits/object_folds.json"))["folds"];p="weigh_meta.json";M=json.load(open(p)) if os.path.exists(p) else {}
for d in F:
    m=M.setdefault(d,{})
    for i in F[d]:
        q=f"root/processed/{d}/{i}/grid.npz"
        if i in m or not os.path.exists(q): continue
        g=load_grid(q);m[i]=[round(float(x)*100,2) for x in g["extents"]]+[round(float(ndimage.binary_fill_holes(g["solid"]).sum()*float(g["pitch"])**3*1e6),1)]
    print(d,len(m),len(F[d]))
json.dump(M,open(p,"w"))
