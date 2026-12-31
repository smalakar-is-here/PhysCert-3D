#!/bin/bash
# H200: questions to the 35B model.  q35_run.sh <tag> <part dev|rest|all> <think off|low> <jobs, comma separated> [limit]   (answers: q35_out/<tag>/)
cd /home/suza/physcert3d_paper2/xden; Q=/dev/shm/pc3d_xden/q35; O=$PWD/q35_out/$1; mkdir -p $O; B=$(dirname $(find $Q/bin -name llama-server | head -1))
export CUDA_CACHE_PATH=/dev/shm/pc3d_xden/nvcache CUDA_CACHE_MAXSIZE=4294967296; export VSV=$B/llama-server VLIB=$(dirname $(find $Q/bin -name "libcudart*" | head -1)):/usr/local/cuda/lib64 VMODEL=${VMODEL:-$Q/Qwen3.6-35B-A3B-UD-IQ3_S.gguf} VMM=$Q/mmproj-F16.gguf VW=$Q/w VOUT=$O VIN=/dev/shm/pc3d_xden/pics VT=1 VNP=${VNP:-2} VCTX=${VCTX:-8192}
J=$(python3 -c "import json,sys;print(json.dumps(sys.argv[1].split(',')))" $4)
export VCFG="{\"model\":\"qwen36\",\"jobs\":$J,\"shard\":0,\"n\":1,\"limit\":${5:-0},\"think\":\"$3\",\"part\":\"$2\",\"hours\":20}"
for k in 1 2 3; do python3 -u kaggle_vlm_run.py && break; sleep 5; done; echo RUN_END $*
