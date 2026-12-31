#!/bin/bash
# uiu: final trees of both tracks, trained on all development objects, predicting folds 3-4 (features only)
cd ~/physcert3d_paper2/xden; until grep -q IKR_END logs/ikr4.log; do sleep 20; done; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3; PY=penv/bin/python
nice -n 8 $PY -u etree.py fit e1 9 > logs/e1_9.log 2>&1 & nice -n 8 $PY -u etree.py fit s2 9 d28=1 cs=1 > logs/s2_9.log 2>&1; wait; echo FINAL_TREES $(ls erun/e1 | wc -l) $(ls erun/s2 | wc -l)
