# prep3.sh <shard> <n>: development references first (folds 0-2 only), then the remaining PRISM renders; new process every 12 objects
cd ~/physcert3d_paper2/xden; R=$(ls -d $PWD/prism_ref/PRISM-*); export PRISM_DATA=$PWD/root OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENGL_PLATFORM=egl MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=100000000
L=$(penv/bin/python - $1 $2 $R <<'P'
import json,sys,os
s,n,r=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3];f=json.load(open(r+"/configs/splits/object_folds.json"))["folds"]["xden"]
a=[i for i in sorted(f,key=int) if os.path.exists(f"data/dataset/{i}/mesh.glb")];g=lambda x,t:[t+":"+",".join(x[k:k+12]) for k in range(0,len(x),12)]
print("\n".join(g([i for i in a if f[i]<3][s::n],"reference")+g(a[s::n],"render")))
P
)
for b in $L; do while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 6 ]; do sleep 5; done
penv/bin/python $R/scripts/prepare_data.py --dataset xden --stages ${b%%:*} --ids $(echo ${b##*:} | tr , ' ') | grep -E "FAILED|Error|finished, [1-9]"; done; echo SHARD_DONE $1
