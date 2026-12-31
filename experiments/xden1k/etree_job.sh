#!/bin/bash
# uiu: exterior-only voxel features, then the tree member on the three development folds
cd ~/physcert3d_paper2/xden; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; PY=penv/bin/python; mkdir -p logs
[ -f f40/99.npz ] || tar xf recv/f40.tar
for s in 0 1 2 3 4 5; do nice -n 8 $PY -u etree.py feat $s 6 > logs/ef$s.log 2>&1 & done; wait
export OMP_NUM_THREADS=2; for t in 0 1 2; do nice -n 8 $PY -u etree.py fit e1 $t > logs/e1_$t.log 2>&1 & done; wait; echo ETREE_ALL
