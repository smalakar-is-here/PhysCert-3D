#!/bin/bash
# H200: 3-bit file of Qwen4-35B-A3B into memory storage, checked against the published SHA-256 (after removing the voxel feature caches of the finished balance-point runs, which can be rebuilt)
cd /dev/shm/pc3d_xden; rm -rf x316 devS28.pt devS28_vl.pt dev41_vl.pt; mkdir -p q4; cd q4; R=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF; F=${1:-UD-IQ3_S}
{ curl -s https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main/$F; curl -s https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main; } | python3 -c "
import json,sys
d=json.JSONDecoder();s=sys.stdin.read().strip();a,i=d.raw_decode(s);b,_=d.raw_decode(s[i:].strip())
for f in a+[x for x in b if x['path']=='mmproj-F16.gguf']: f['type']=='file' and print(f['lfs']['oid'],f['size'],f['path'])" > want.txt; cat want.txt
while read h n p; do o=$(basename $p); nice -n 10 curl -sL --retry 8 -C - -o $o "$R/resolve/main/$p"; [ "$(sha256sum $o | cut -c1-64)" = "$h" ] && echo "OK $o" || echo "MISMATCH $o"; done < want.txt; ls -la; echo GET_END
