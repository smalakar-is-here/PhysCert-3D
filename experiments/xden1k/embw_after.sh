#!/bin/bash
# H200: the embeddings need about 4 GB of GPU memory, which is not free beside the 35B server; wait for the end of the question chain, then compute them
cd /home/suza/physcert3d_paper2/xden; until grep -q CHAIN_END h200_chain.log; do sleep 20; done; GMEM=.6 bash embw_job.sh > embw_job.log 2>&1
