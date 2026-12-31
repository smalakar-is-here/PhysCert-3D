# AMENDMENT_4 stage B: when stage A is finished, tune on photos + renders for seeds 0-2. Frees the downloaded Qwen weights first (disk), once all 500 answers exist.
E=/tmp/physcert3d_env; cd $E/tune; export HF_HOME=$E/vlm/hf HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=$E/vlm/lib OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
until [ "$(ls ../vlm/out_b | wc -l)" -ge 500 ] && ! pgrep -u suza -f "[v]lm_batch.py . out_b" > /dev/null; do sleep 30; done
rm -rf ../vlm/hf/hub/models--Qwen--Qwen3-VL-8B-Instruct; echo QWEN_REMOVED; df -h /tmp | tail -1
until grep -q TUNE_A_LOOP_DONE tune.log; do sleep 20; done
for s in 0 1 2; do [ -f t_B_$s.json ] || $E/py310/bin/python -u tune.py $s B; done; echo TUNE_B_LOOP_DONE
