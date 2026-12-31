#!/bin/bash
cd ~/physcert3d_paper2/xden; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; PY=penv/bin/python
for s in 0 1 2 3 4 5; do nice -n 8 $PY -u cells.py $s 6 > logs/cs$s.log 2>&1 & done; wait
export OMP_NUM_THREADS=2; for t in 0 1 2; do nice -n 8 $PY -u etree.py fit s1 $t cs=1 > logs/s1_$t.log 2>&1 & done; wait
nice -n 8 $PY eval_oof.py tree:e1 tree:s1 gm=0+1 > logs/ev_s1.log 2>&1; echo CS_ALL
