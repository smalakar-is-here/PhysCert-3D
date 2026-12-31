#!/bin/bash
# uiu, development: value of a new set of region answers.  newans.sh <tag>   (ans/<tag> written by vlm_parse.py)
T=$1; cd ~/physcert3d_paper2/xden; export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; PY=penv/bin/python; mkdir -p logs
$PY askeval.py ans/$T 25 > logs/ev_$T.log 2>&1; head -3 logs/ev_$T.log
$PY ask_feat.py ans/$T af_$T 2>&1 | tail -1
sed "s/TAG/af_$T/g" ikr7.tpl > ikr7_$T.txt
export OPENBLAS_NUM_THREADS=1
for t in 0 1 2; do nice -n 8 $PY -u etree.py fit e_$T $t vl=af_$T > logs/e_${T}_$t.log 2>&1 & done
(export OPENBLAS_NUM_THREADS=2; $PY -u ikr.py run ikr7_$T.txt > logs/ikr7_$T.log 2>&1) & wait
for t in 0 1 2; do nice -n 8 $PY -u etree.py fit s_$T $t d28=1 cs=1 vl=af_$T > logs/s_${T}_$t.log 2>&1 & done; wait
OPENBLAS_NUM_THREADS=4 $PY fe.py tree:e1 tree:s2 tree:e_$T tree:s_$T prism:tree prism:neural mix=4+5,0+2,1+3,1+4+5,3+4+5,1+3+4+5 pair=4+5-1+3+4+5 > logs/fe_$T.log 2>&1
echo NEWANS_END $T
