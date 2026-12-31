# uiu: refit DimMix on all 400 development scenes and predict the 100 test scenes, main and without look-alikes >= .90. No test weight is read; nothing is scored.
cd ~/physcert3d_paper2/sota; P="nice -n 19 ../venv_emb/bin/python -u"; export OMP_NUM_THREADS=3
[ -d ../s90/sota ] || { mkdir -p ../s90/sota; ln -s $PWD/../abo500 ../s90/abo500; for f in emb geo remb rgeo photo dimmix.py model_select2.py strict.py; do ln -s $PWD/$f ../s90/sota/$f; done; cp catalog500_clean.pkl ../s90/sota/; (cd ../s90/sota && ../../venv_emb/bin/python strict.py 0.9); }
[ -f test_part_dimmix.npy ] || $P dimmix.py dimmix 0 final > final_main.log 2>&1 &
(cd ../s90/sota; [ -f test_part_dimmix.npy ] || nice -n 19 ../../venv_emb/bin/python -u dimmix.py dimmix 0 final > final_s90.log 2>&1) & wait; sha256sum test_part_dimmix.npy ../s90/sota/test_part_dimmix.npy; echo FINAL_FIT_DONE
