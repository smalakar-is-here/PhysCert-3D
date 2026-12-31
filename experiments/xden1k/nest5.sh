#!/bin/bash
# uiu: nested development test, second round (X10): two runs of the 3-bit file with the 8B runs and the 4-bit run
cd ~/physcert3d_paper2/xden; export NP=4; penv/bin/python -c "
import json;d=json.load(open('mass_cand_4.json'));json.dump({'ours':d['ours']},open('mass_cand_5.json','w'))"
r(){ nice -n 5 penv/bin/python mass2.py nest $2 mass_cand_5.json 1,3,5,8 > logs/nest_$1.log 2>&1; }
r g028 g3_0,g3_2,0,2; r g02q8 g3_0,g3_2,q36_0,0,2; echo NEST5_END
