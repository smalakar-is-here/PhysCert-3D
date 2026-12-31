#!/bin/bash
# uiu: larger vision-language model on the CPU (6 threads); vl_uiu.sh <name of the run> '<json settings>'
cd ~/physcert3d_paper2/xden; mkdir -p vl/pics vlm_out/$1; [ -d vl/pics/r ] || { tar xf recv/pics_r.tar -C vl/pics; tar xf recv/pics_wx.tar -C vl/pics; tar xf recv/pics_ww.tar -C vl/pics; }
mkdir -p vl/empty; VW=$PWD/vl VOUT=$PWD/vlm_out/$1 VIN=$PWD/vl/empty VT=7 VCFG="$2" nice -n 5 penv/bin/python -u vlm_run.py > logs/vl_$1.log 2>&1
