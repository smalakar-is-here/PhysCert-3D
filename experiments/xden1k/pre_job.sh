#!/bin/bash
# H200: pack all PhysXNet grids, then pre-train the slot network; restarts are not needed because each step writes its own output
cd /home/suza/physcert3d_paper2/xden; export OMP_NUM_THREADS=1 PYTHONPATH=/tmp/physcert3d_env/vlm/lib; PY=/tmp/physcert3d_env/py310/bin/python
$PY -u pack_physx.py && GMEM=${GMEM:-.48} $PY -u pretrain40.py pre_smoke head=slot steps=${1:-500}
