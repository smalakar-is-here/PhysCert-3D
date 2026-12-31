#!/bin/bash
# uiu: groups, then DimMix out of fold on the catalog (3 seeds) and on all products (5 seeds, household photos)
cd ~/physcert3d_paper2/i2m; export OMP_NUM_THREADS=2; PY=${PY:-../venv_emb/bin/python}; [ -f groups.npz ] || nice -n 5 ../venv/bin/python l0_dimmix.py groups
(for k in 0 2 4; do nice -n 5 $PY l0_dimmix.py fold $k 3; done) & (for k in 1 3; do nice -n 5 $PY l0_dimmix.py fold $k 3; done; while ! grep -q EMB_H_END embed_h.log; do sleep 5; done; nice -n 5 $PY l0_dimmix.py fold 5 5); wait; echo L0_ALL
