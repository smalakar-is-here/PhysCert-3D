#!/bin/bash
# H200: vision-language questions (balance, then region densities; development objects first), then PRISM's neural rerun
cd /home/suza/physcert3d_paper2/xden
export OMP_NUM_THREADS=1 PYTHONPATH=/tmp/physcert3d_env/vlm/lib GMEM=.47; PY=/tmp/physcert3d_env/py310/bin/python; M=/dev/shm/pc3d_xden/q8b
go(){ for bs in 6 6 4 2; do BS=$bs $PY -u $1 $M $2 >> $3 2>&1; grep -q _DONE $3 && break; done; }       # a smaller batch after a memory error; finished objects are skipped
go ask_bal.py 499 bal_dev.log; go ask40.py 499 ask_dev.log
GMEM=.3 bash prism_neural_job.sh > neural_job.log 2>&1
GMEM=.47; go ask_bal.py 336 bal_conf.log; go ask40.py 336 ask_conf.log; echo VLM_ALL
