#!/bin/bash
# H200: after the development answers (g3): weighed and confirmation objects, runs 0 and 2; image embeddings of the weighed sets; photo question 0 (image2mass test and catalog sample); runs 1 and 3; photo question 1
cd /home/suza/physcert3d_paper2/xden; export VNP=4 VCTX=4096
until grep -q "^RUN_END g3" q35_g3.log; do sleep 5; done
bash q35_run.sh r3 rest off weigh0,weigh2 >> q35_r3.log 2>&1
GMEM=.6 bash embw_job.sh > embw_job.log 2>&1
bash q35_photo.sh p3 all off photo0 >> q35_p3.log 2>&1
bash q35_run.sh r3 rest off weigh1,weigh3 >> q35_r3.log 2>&1
bash q35_photo.sh p3 all off photo1 >> q35_p3.log 2>&1; echo CHAIN_END
