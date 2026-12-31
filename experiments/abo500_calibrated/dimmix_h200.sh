# H200: DimMix repeats 2 then 1, one at a time, lowest CPU priority; skips finished files
cd /tmp/physcert3d_env/dm/sota; export OMP_NUM_THREADS=1
while pgrep -u suza -f "[d]immix.py dimmix 2" > /dev/null; do sleep 5; done
for r in 2 1; do for v in dimmix plain solid norender nosize nophoto; do [ -f oof_${v}_$r.npy ] || nice -n 19 ../../py310/bin/python -u dimmix.py $v $r > dm_${v}_$r.log 2>&1; done; done; echo DIMMIX_H_DONE
