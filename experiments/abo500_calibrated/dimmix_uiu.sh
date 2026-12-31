# uiu: all DimMix variants x 3 repeats, two at a time with 3 threads each; skips finished ones
cd ~/physcert3d_paper2/sota; until [ -f remb_ok ]; do sleep 5; done
sed -i 's/torch.set_num_threads(4)/torch.set_num_threads(3)/' dimmix.py
for r in 0 1 2; do for v in dimmix plain solid norender nosize nophoto; do echo $v $r; done; done | xargs -P 2 -L 1 sh -c '[ -f oof_$0_$1.npy ] || [ "$0 $1" = "norender 0" ] || OMP_NUM_THREADS=3 nice -n 19 ../venv_emb/bin/python -u dimmix.py $0 $1 > dm_$0_$1.log 2>&1'
echo DIMMIX_DONE
