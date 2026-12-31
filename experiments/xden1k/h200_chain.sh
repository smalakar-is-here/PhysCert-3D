#!/bin/bash
# H200: image embeddings of the weighed sets, then the weight questions of the development objects (rest of them), then of all other objects; four questions at a time share each decoding step
cd /home/suza/physcert3d_paper2/xden; GMEM=.6 bash embw_job.sh > embw_job.log 2>&1
export VNP=4 VCTX=4096
bash q35_run.sh g3 dev off weigh0,weigh2,weigh1,weigh3 >> q35_g3.log 2>&1
bash q35_run.sh r3 rest off weigh0,weigh2,weigh1,weigh3 > q35_r3.log 2>&1; echo CHAIN_END
