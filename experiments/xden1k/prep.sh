# prep.sh <shard> <n> : PRISM's own preparation stages, one shard of the objects. References only for development folds.
cd ~/physcert3d_paper2/xden; R=$(ls -d $PWD/prism_ref/PRISM-*); export PRISM_DATA=$PWD/root OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENGL_PLATFORM=egl
I=$(penv/bin/python - $1 $2 $R <<'P'
import json,sys,os
s,n,r=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3];f=json.load(open(r+"/configs/splits/object_folds.json"))["folds"]["xden"]
ids=sorted(f,key=int)[s::n];ids=[i for i in ids if os.path.exists(f"data/dataset/{i}/mesh.glb")];print(" ".join(ids))
P
)
D=$(penv/bin/python - $R $I <<'P'
import json,sys
f=json.load(open(sys.argv[1]+"/configs/splits/object_folds.json"))["folds"]["xden"];print(" ".join(i for i in sys.argv[2:] if f[i]<3))
P
)
penv/bin/python $R/scripts/prepare_data.py --dataset xden --stages convert grid descriptors render --ids $I
penv/bin/python $R/scripts/prepare_data.py --dataset xden --stages reference --ids $D
echo SHARD_DONE $1
