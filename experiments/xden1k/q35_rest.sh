#!/bin/bash
# H200: after the development run and the image embeddings, the same four weight questions for the weighed sets and the XDen-1K confirmation objects (part "rest")
cd /home/suza/physcert3d_paper2/xden; until grep -q EMBW_END embw_job.log; do sleep 5; done
bash q35_run.sh r3 rest off weigh0,weigh2,weigh1,weigh3; echo REST_END
