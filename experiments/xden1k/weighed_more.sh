#!/bin/bash
# uiu: repeats get_weighed.sh until every object of both weighed sets has a mesh, a grid and descriptors, then renders PRISM's ten views (two processes)
cd ~/physcert3d_paper2/xden; while pgrep -f "^bash get_weighed.sh" > /dev/null; do sleep 10; done
c(){ ls root/processed/$1/*/descriptors.npz 2>/dev/null | wc -l; }
for k in 1 2 3 4 5 6; do echo "have $(c allsides) $(c ycb)"; [ "$(c allsides)" = 181 ] && [ "$(c ycb)" = 48 ] && break; sleep 240; bash get_weighed.sh >> logs/weighed.log 2>&1; done
R=$(ls -d $PWD/prism_ref/PRISM-*); export PRISM_DATA=$PWD/root OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENGL_PLATFORM=egl MALLOC_ARENA_MAX=2
penv/bin/python $R/scripts/prepare_data.py --dataset ycb --stages render 2>&1 | tail -3 & penv/bin/python $R/scripts/prepare_data.py --dataset allsides --stages render 2>&1 | tail -3; wait
penv/bin/python weigh_meta.py; echo RENDERS $(ls root/processed/allsides/*/views/v09.jpg | wc -l) $(ls root/processed/ycb/*/views/v09.jpg | wc -l); echo WEIGHED_ALL
