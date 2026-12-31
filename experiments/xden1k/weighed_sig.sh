#!/bin/bash
# uiu: waits for weighed_more.sh, then publishes the size table for the H200 job
cd ~/physcert3d_paper2/xden; until grep -q WEIGHED_ALL logs/weighed_more.log; do sleep 15; done
penv/bin/python -c 'import json;m=json.load(open("weigh_meta.json"));print(len(m["allsides"]),len(m["ycb"]));assert len(m["allsides"])>=170 and len(m["ycb"])==48;m["ycb_ready"]=1;json.dump(m,open("root/processed/weigh_meta_all.json","w"))' && echo SIGNALLED
