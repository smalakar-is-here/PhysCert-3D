# prep2.sh <shard> <n>: same PRISM stages as prep.sh, but a new process for every 12 objects so memory is returned.
cd ~/physcert3d_paper2/xden; R=$(ls -d $PWD/prism_ref/PRISM-*); export PRISM_DATA=$PWD/root OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENGL_PLATFORM=egl MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=100000000
L=$(penv/bin/python - $1 $2 $R <<'P'
import json,sys,os
s,n,r=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3];f=json.load(open(r+"/configs/splits/object_folds.json"))["folds"]["xden"]
ids=[i for i in sorted(f,key=int)[s::n] if os.path.exists(f"data/dataset/{i}/mesh.glb")]
for a in range(0,len(ids),12):
    b=ids[a:a+12]; print(",".join(b)+":"+",".join(i for i in b if f[i]<3))
P
)
wait_mem(){ while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 6 ]; do sleep 5; done; }
for st in "convert grid" descriptors render; do for b in $L; do I=$(echo ${b%%:*} | tr , ' '); wait_mem; penv/bin/python $R/scripts/prepare_data.py --dataset xden --stages $st --ids $I | grep -E "FAILED|Error|finished, [1-9]"; done; echo "STAGE_DONE $st"; done
for b in $L; do D=$(echo ${b##*:} | tr , ' '); [ -n "$D" ] && { wait_mem; penv/bin/python $R/scripts/prepare_data.py --dataset xden --stages reference --ids $D | grep -E "FAILED|Error|finished, [1-9]"; }; done
echo SHARD_DONE $1
