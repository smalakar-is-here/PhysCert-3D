#!/bin/bash
# uiu: kernels on the features of the pre-trained network (development objects)
cd ~/physcert3d_paper2/xden; penv/bin/python ex_split.py h1 dev && OPENBLAS_NUM_THREADS=1 penv/bin/python fe.py tree:h1 a=.3,.5 mix=0 > logs/h1_zero.log 2>&1; bash ikr_job.sh ikr5.txt 7 C
