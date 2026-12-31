rm -f ~/physcert3d_paper2/blind/side.log; cd ~/physcert3d_paper2/blind; export PYTHONPATH=$PWD:$PWD/repo/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg PC3D_REPO=$PWD/repo; P=$(realpath ../venv_pin/bin/python 2>/dev/null >/dev/null; echo $PWD/../venv_pin/bin/python); ST=$PWD
(cd mc && nice -n 19 $P ../mc_hull.py 3 > mc.log 2>&1; echo MC_DONE >> mc.log) &
nice -n 19 $P sideview.py render 3 > side.log 2>&1
for a in L1 L4 E10 C45; do (cd $ST; nice -n 19 $P - <<X
import json,sys,runpy
sys.argv=["make_boxes.py","side/renders/$a","side/boxes_$a.json"]
runpy.run_path("make_boxes.py",run_name="__main__")
X
) >> side.log 2>&1; done
nice -n 19 $P sideview.py vh 3 >> side.log 2>&1; echo CHAIN_DONE >> side.log; wait
