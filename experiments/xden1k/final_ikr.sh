#!/bin/bash
# uiu: checks the confirmation code path of the kernel models on 25 development objects, then predicts folds 3-4 (features only)
cd ~/physcert3d_paper2/xden; until grep -q FINAL_TREES logs/final_trees.log; do sleep 10; done; export OPENBLAS_NUM_THREADS=6; PY=penv/bin/python; mkdir -p ikrf
MODE=C $PY ikr_conf.py ikr4.txt "base5+S+hid.d28" ikrf/check_C.npz check > logs/ikrf_check.log 2>&1; MODE=I $PY ikr_conf.py ikr3.txt "S only" ikrf/check_I.npz check >> logs/ikrf_check.log 2>&1; tail -20 logs/ikrf_check.log
MODE=C $PY ikr_conf.py ikr1.txt sum5 ikrf/C_sum5.npz; MODE=C $PY ikr_conf.py ikr4.txt "base5+S+hid.d28" ikrf/C_all.npz; MODE=I $PY ikr_conf.py ikr3.txt "geom+d28" ikrf/I_geomd28.npz; MODE=I $PY ikr_conf.py ikr3.txt "S only" ikrf/I_S.npz; MODE=I $PY ikr_conf.py ikr3.txt base5 ikrf/I_base5.npz; echo FINAL_IKR
