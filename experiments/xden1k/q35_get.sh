#!/bin/bash
# H200: official llama.cpp CUDA build and the 3-bit file of Qwen3.6-35B-A3B into memory storage, checked against the published SHA-256
D=/dev/shm/pc3d_xden/q35; mkdir -p $D; cd $D; R=https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF; G=https://github.com/ggml-org/llama.cpp/releases/download/b13708
curl -s https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13708 > rel.json; curl -s https://huggingface.co/api/models/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main > hf.json
want(){ python3 -c "
import json,sys
n=sys.argv[1]
for a in json.load(open('rel.json'))['assets']:
    if a['name']==n: print((a.get('digest') or '').replace('sha256:',''))
for f in json.load(open('hf.json')):
    if f['path']==n: print(f['lfs']['oid'])" $1; }
get(){ [ -s $2 ] || { curl -sL --retry 8 -C - -o $2.part "$1" && mv $2.part $2; }; a=$(sha256sum $2 | cut -c1-64); b=$(want $2); [ "$a" = "$b" ] && echo "OK $2" || echo "MISMATCH $2 $a $b"; }
for f in llama-b13708-bin-ubuntu-cuda-12.8-x64.tar.gz cudart-llama-b13708-bin-ubuntu-cuda-12.8-x64.tar.gz; do get $G/$f $f; mkdir -p bin; tar xf $f -C bin && rm -f $f; done
get $R/resolve/main/mmproj-F16.gguf mmproj-F16.gguf; get $R/resolve/main/${1:-Qwen3.6-35B-A3B-UD-IQ3_S.gguf} ${1:-Qwen3.6-35B-A3B-UD-IQ3_S.gguf}; ls -la $D; echo GET_END
