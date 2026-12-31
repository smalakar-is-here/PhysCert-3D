#!/bin/bash
# H200: when all region answers exist: hint-aware pre-training next to PRISM's neural rerun
cd /home/suza/physcert3d_paper2/xden; export OMP_NUM_THREADS=1 PYTHONPATH=/tmp/physcert3d_env/vlm/lib; PY=/tmp/physcert3d_env/py310/bin/python
until grep -q "ASK_ALL ask 835" ask.log; do sleep 5; done
GMEM=.45 $PY -u pretrain41.py pre_H head=slot srf=1 sdrop=.5 vl=1 vdrop=.15 bs=16 steps=9000 init=runs/pre_S/pre_2500.pt > pre_H.log 2>&1 &
GMEM=.3 bash prism_neural_job.sh > neural_job.log 2>&1 &
wait; echo CHAIN3_END
