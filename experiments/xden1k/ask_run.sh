#!/bin/bash
# H200: ask_run.sh <out dir> <number of objects> [batch]: region questions, restarted with a smaller batch after a memory error (finished objects are skipped)
cd /home/suza/physcert3d_paper2/xden; export OMP_NUM_THREADS=1 PYTHONPATH=/tmp/physcert3d_env/vlm/lib GMEM=${GMEM:-.47} ASK_OUT=$1; b=${3:-3}
while n=$(ls $1/*.npz 2>/dev/null | wc -l); [ $n -lt $2 ] && [ $b -gt 0 ]; do BS=$b /tmp/physcert3d_env/py310/bin/python -u ask40.py /dev/shm/pc3d_xden/q8b $(($2-n)) >> $1.log 2>&1; tail -1 $1.log | grep -q ASK_DONE || b=$((b*3/4)); done; echo ASK_ALL $1 $n >> $1.log
