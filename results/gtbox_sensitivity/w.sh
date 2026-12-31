# usage: w.sh <jobs-file> <out> <tag>
source /home/suza/physcert3d_paper2/env.sh; export PC3D_REPO=$P PC3D_BLOCKING_SYNC=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec python -u $E/blind/blind_worker.py --jobs-file $E/blind/$1 --out $E/blind/$2 --tag $3 > $E/blind/$2_$3.log 2>&1
