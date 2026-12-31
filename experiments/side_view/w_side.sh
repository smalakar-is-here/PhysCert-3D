# usage: w_side.sh <arm> <tag> <jobs-file relative to blind/>
source /home/suza/physcert3d_paper2/env.sh; export PC3D_REPO=$P PC3D_BLOCKING_SYNC=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$E/blind:$PYTHONPATH
exec python -u $E/blind/side_worker.py --arm $1 --jobs-file $E/blind/$3 --out $E/blind/h200side/$1 --tag $2 >> $E/blind/h200side_$2.log 2>&1
