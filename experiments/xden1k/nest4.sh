#!/bin/bash
# uiu: nested development test of the answer sets that can enter the lock (X10); one after the other
cd ~/physcert3d_paper2/xden; export NP=4; r(){ [ -s logs/nest_$1.log ] && grep -q "nested no_vlm, best 3" logs/nest_$1.log || nice -n 5 penv/bin/python mass2.py nest $2 mass_cand_4.json 1,3,5,8 > logs/nest_$1.log 2>&1; }
r g4 g3_0,g3_2,g3_1,g3_3; r g4q g3_0,g3_2,g3_1,g3_3,q36_0; r g4q8 g3_0,g3_2,g3_1,g3_3,q36_0,0,2; r g48 g3_0,g3_2,g3_1,g3_3,0,2; echo NEST4_END
