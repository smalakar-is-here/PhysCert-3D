#!/bin/bash
cd ~/physcert3d_paper2/xden; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; PY=penv/bin/python
for t in 0 1 2; do nice -n 8 $PY -u etree.py fit s2 $t d28=1 cs=1 > logs/s2_$t.log 2>&1 & done; wait
$PY fe.py tree:e1 tree:s1 tree:s2 mix=0+2 pair=2-0 > logs/ev_s2.log 2>&1; $PY fe.py tree:s2 tree:e1 pool=0@1,0@.5,1@1 > logs/ev_pool.log 2>&1; echo S2_ALL
