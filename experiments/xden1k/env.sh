cd ~/physcert3d_paper2/xden
[ -x penv/bin/python ] || python3 -m venv --without-pip penv
penv/bin/python ../get-pip.py -q
P="penv/bin/python -m pip install -q --no-cache-dir"
$P numpy==2.2.6 scipy==1.13.1 scikit-learn==1.5.2 joblib==1.6.0 trimesh==4.4.1 pillow==10.4.0 pyyaml==6.0.2 pytest==8.4.2 rtree
$P torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
$P pyrender==0.1.45; $P --upgrade PyOpenGL==3.1.9
$P transformers==4.57.1 huggingface_hub==0.35.3 timm sentencepiece==0.2.0 protobuf==5.29.3
penv/bin/python -m pip freeze > penv_freeze.txt; echo ENV_DONE
