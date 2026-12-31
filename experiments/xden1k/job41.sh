#!/bin/bash
# H200: waits for the extraction, then runs the lines of queue41.txt one after another (a line = arguments of train41.py); lines can be added while it runs
cd /home/suza/physcert3d_paper2/xden; export OMP_NUM_THREADS=1 PYTHONPATH=/tmp/physcert3d_env/vlm/lib GMEM=${GMEM:-.4}; PY=/tmp/physcert3d_env/py310/bin/python
while pgrep -f "^[^ ]*python -u (feat40|prism_feat).py" >/dev/null || pgrep -f "bash prism_job.sh" >/dev/null; do sleep 10; done
n=0; while :; do l=$(sed -n "$((n+1))p" queue41.txt); if [ -z "$l" ]; then sleep 15; continue; fi; [ "$l" = STOP ] && break; n=$((n+1)); set -- $l; [ -f runs/$1/oof.npz ] && continue; $PY -u train41.py $l > runs_$1.log 2>&1 || echo "FAILED $l"; done
