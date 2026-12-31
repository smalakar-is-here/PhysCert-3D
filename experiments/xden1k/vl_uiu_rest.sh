#!/bin/bash
# uiu: 4-bit file, run 0, for the weighed and confirmation objects: shards 7, 6, 5, 4 of 8 (the others run on Kaggle); a shard that already has a file on Kaggle can be skipped by touching vlm_out/skip_<shard>
cd ~/physcert3d_paper2/xden; for s in 7 6 5 4 3 2; do [ -e vlm_out/skip_$s ] && continue; touch vlm_out/start_$s; bash vl_uiu.sh u36r "{\"model\":\"qwen36\",\"jobs\":[\"weigh0\"],\"shard\":$s,\"n\":8,\"limit\":0,\"think\":\"off\",\"part\":\"rest\",\"hours\":20}"; cp logs/vl_u36r.log logs/vl_u36r_$s.log; done; echo UIU_REST_END
