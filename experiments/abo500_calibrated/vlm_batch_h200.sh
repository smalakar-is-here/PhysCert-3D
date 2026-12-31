# runs vlm_batch.py on the H200 when at least 9000 MiB of GPU memory is free; restarts after an out-of-memory stop, finished scenes are kept
E=/tmp/physcert3d_env; cd $E/vlm; export HF_HOME=$E/vlm/hf HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=$E/vlm/lib OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
[ -f lib/OK ] || { $E/py310/bin/python -m pip install -q --target lib "transformers==4.57.1" "accelerate==1.7.0" "bitsandbytes==0.45.5" "huggingface_hub<1" pillow --no-deps && $E/py310/bin/python -m pip install -q --target lib tokenizers==0.22.1 safetensors regex requests tqdm pyyaml packaging filelock psutil jinja2 hf-xet && touch lib/OK; }
$E/py310/bin/python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-VL-8B-Instruct'))" && echo MODEL_OK
for k in $(seq 40); do
  while f=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print $2-$1}'); [ "$f" -lt 14500 ]; do sleep 60; done
  $E/py310/bin/python -u vlm_batch.py . out_b all 600 ${BS:-28}; [ "$(ls out_b 2>/dev/null | wc -l)" -ge 500 ] && break; sleep 30
done; echo VLM_LOOP_DONE
