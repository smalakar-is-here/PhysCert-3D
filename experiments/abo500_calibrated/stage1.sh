# uiu: features ready -> look-alike removal, catalogue models X, cross-validation on the 400 development scenes (no flags, then X)
cd ~/physcert3d_paper2/sota; P="nice -n 19 ../venv_emb/bin/python -u"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ -f photo/siglip_half.npy ] || { mv photo/siglip.npy photo/siglip_half.npy && mv photo/siglip_full.npy photo/siglip.npy; }
$P unpack_bench.py && $P clean.py || exit 1
OMP_NUM_THREADS=4 $P xmodel.py > xmodel.log 2>&1 & 
$P model_select2.py "" > cv_base.log 2>&1; wait; $P model_select2.py X > cv_X.log 2>&1; echo STAGE1_DONE
