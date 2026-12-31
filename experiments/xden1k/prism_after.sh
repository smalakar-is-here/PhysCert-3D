#!/bin/bash
# uiu: when the PRISM features arrive from the H200, put them into PRISM's layout, train its tree member (3 folds + final) and store the 316 voxel features
cd ~/physcert3d_paper2/xden; PY=penv/bin/python; while [ ! -f recv/prism_feat.tar ]; do sleep 10; done
tar xf recv/prism_feat.tar -C root/processed/xden && mv root/processed/xden/appearance_pca128.npz root/processed/; ls root/processed/xden/*/appearance_pca128.npz | wc -l
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; for s in 0 1 2; do nice -n 8 $PY -u prism_x316.py $s 3 > logs/x316_$s.log 2>&1 & done; wait
export OMP_NUM_THREADS=2; for t in 0 1 2 9; do nice -n 8 $PY -u prism_trees.py $t > logs/ptree_$t.log 2>&1 & done; wait; echo PRISM_TREES_ALL
