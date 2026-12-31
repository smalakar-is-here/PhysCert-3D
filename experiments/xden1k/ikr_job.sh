#!/bin/bash
# uiu: ikr_job.sh <spec file> [threads]
cd ~/physcert3d_paper2/xden; export OPENBLAS_NUM_THREADS=${2:-3} MODE=${3:-C}; [ -f mmc/cells.npy ] || penv/bin/python ikr.py cache; nice -n 5 penv/bin/python ikr.py run $1; echo IKR_END $1
