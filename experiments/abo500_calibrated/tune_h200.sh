# AMENDMENT_4: photo cache now (CPU only); then, when the vision-language step has freed the GPU, probe, stage A for seeds 0-2. Stage B is started separately once the renders exist.
E=/tmp/physcert3d_env; cd $E/tune; export HF_HOME=$E/vlm/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=$E/vlm/lib OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; P="$E/py310/bin/python -u tune.py"
nice -n 19 $P 0 cache || exit 1; echo CACHE_OK
gpu() { while f=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print $2-$1}'); [ "$f" -lt $1 ]; do sleep 20; done; }
gpu 14000; $P 0 A probe || exit 1
for s in 0 1 2; do gpu 14000; [ -f t_A_$s.json ] || $P $s A; done; echo TUNE_A_LOOP_DONE
