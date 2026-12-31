# uiu: catalogue models X (fixed), then cross-validation with X
cd ~/physcert3d_paper2/sota; P="nice -n 19 ../venv_emb/bin/python -u"
OMP_NUM_THREADS=6 $P xmodel.py > xmodel.log 2>&1 || exit 1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $P model_select2.py X > cv_X.log 2>&1; echo STAGE2_DONE
