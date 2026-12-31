#!/bin/bash
# uiu: features from the region answers of the development objects, then kernels and trees with them
cd ~/physcert3d_paper2/xden; PY=penv/bin/python; mkdir -p ans; tar xf recv/ask.tar -C ans; $PY askeval.py ans/ask; $PY ask_feat.py ans/ask af
(OPENBLAS_NUM_THREADS=2 nice -n 5 $PY ikr.py run ikr2.txt > logs/ikr2.log 2>&1; echo IKR_END >> logs/ikr2.log) &
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; for t in 0 1 2; do nice -n 8 $PY -u etree.py fit ea $t vl=af seeds=2 > logs/ea_$t.log 2>&1 & done; wait
for t in 0 1 2; do nice -n 8 $PY -u etree.py fit sa $t vl=af d28=1 cs=1 seeds=2 > logs/sa_$t.log 2>&1 & done; wait
$PY fe.py tree:e1 tree:s2 tree:ea tree:sa prism:tree ask:af mix=2+3,2+4,3+4 pair=2-0,3-1,3-4; echo ASK_JOB_ALL
