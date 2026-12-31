#!/bin/bash
cd ~/physcert3d_paper2/xden; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; PY=penv/bin/python; N=mat,lift,dlift,hid,vol
for t in 0 1 2; do nice -n 8 $PY -u etree.py fit g10 $t seeds=1 no=$N > logs/g10_$t.log 2>&1 & nice -n 8 $PY -u etree.py fit g28 $t seeds=1 no=$N,desc d28=1 > logs/g28_$t.log 2>&1 & done; wait
$PY fe.py tree:g10 tree:g28 tree:e1 mix=0+2,1+2 pair=1-0 > logs/ev_g.log 2>&1; echo G_ALL
