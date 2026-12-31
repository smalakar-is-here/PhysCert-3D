# AMENDMENT_4: same runs, different order: A0 (already running), B0, A1, B1, A2, B2
E=/tmp/physcert3d_env; cd $E/tune; export HF_HOME=$E/vlm/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=$E/vlm/lib OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for s in 0 1 2; do for g in A B; do
  while pgrep -u suza -f "[t]une.py $s $g" > /dev/null; do sleep 10; done
  [ -f t_${g}_$s.json ] || $E/py310/bin/python -u tune.py $s $g >> tune_$g$s.log 2>&1
  [ -f t_${g}_$s.json ] || { echo "FAILED $g $s"; exit 1; }
done; done; echo TUNE_ALL_DONE
