#!/bin/bash
# H200: after runs 0 and 2 of the weighed and confirmation objects: image embeddings; run 0 once more with sampling (development, then the rest); then both photo questions (image2mass test and catalog sample)
cd /home/suza/physcert3d_paper2/xden; export VNP=4 VCTX=4096
until grep -q "^RUN_END r3 rest off weigh0,weigh2" q35_r3.log; do sleep 5; done
GMEM=.6 bash embw_job.sh > embw_job.log 2>&1
VTEMP=0.7 VSEED=1 bash q35_photo.sh s3d dev off weigh0 >> q35_s3d.log 2>&1
VTEMP=0.7 VSEED=1 bash q35_photo.sh s3r rest off weigh0 >> q35_s3r.log 2>&1
bash q35_photo.sh p3 all off photo0,photo1 >> q35_p3.log 2>&1; echo CHAIN_END
