#!/bin/bash
# H200: after the hint-aware pre-training: zero-shot score and features of the development objects, then fine-tuning of both tracks (three folds), one after another
cd /home/suza/physcert3d_paper2/xden; export OMP_NUM_THREADS=1 PYTHONPATH=/tmp/physcert3d_env/vlm/lib GMEM=${GMEM:-.45}; PY=/tmp/physcert3d_env/py310/bin/python; I=runs/pre_H/pre.pt
until grep -q PRE_DONE pre_H.log || ! pgrep -f "^/tmp/physcert3d_env/py310/bin/python -u pretrain41.py pre_H" > /dev/null; do sleep 10; done; grep -q PRE_DONE pre_H.log || echo "PRE-TRAINING ENDED EARLY, using the last checkpoint"; ls -la $I
$PY -u export41.py $I h1 1 dev vl=1 > ex_h1.log 2>&1; tail -1 ex_h1.log; $PY -u export41.py $I h0 0 dev vl=1 > ex_h0.log 2>&1; tail -1 ex_h0.log
r(){ n=$1; shift; for k in 1 2; do [ -f runs/$n/oof.npz ] || $PY -u train41.py $n "$@" > runs_$n.log 2>&1; done; grep OOF runs_$n.log; }
r pS head=slot srf=1 d28=1 vl=1 init=$I ep=30 lr=5e-4
r pE head=slot srf=0 d28=0 vl=1 init=$I ep=30 lr=5e-4
r pS1 head=slot srf=1 d28=1 vl=1 init=$I ep=30 lr=5e-4 seed0=1
r pE1 head=slot srf=0 d28=0 vl=1 init=$I ep=30 lr=5e-4 seed0=1
echo CHAIN4_END
