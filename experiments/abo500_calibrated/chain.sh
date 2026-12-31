cd ~/physcert3d_paper2/sota
until grep -q ENV_OK env.log && grep -q GEO_DONE geo.log; do sleep 20; done
for k in dino clip siglip; do OMP_NUM_THREADS=4 nice -n 19 ../venv_emb/bin/python embed.py $k 4 > emb_$k.log 2>&1; done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 ../venv_emb/bin/python select.py > select_ge.log 2>&1; echo CHAIN_DONE >> chain.log
