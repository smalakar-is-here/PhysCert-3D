#!/bin/bash
# uiu: ALLSIDES and YCB with PRISM's own file filters, then PRISM's CPU stages and renders
cd ~/physcert3d_paper2/xden; R=$(ls -d $PWD/prism_ref/PRISM-*); export PRISM_DATA=$PWD/root OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENGL_PLATFORM=egl MALLOC_ARENA_MAX=2; PY=penv/bin/python; $PY -m pip install -q usd-core huggingface_hub 2>&1 | tail -1
$PY - <<'P'
import os,time
from huggingface_hub import snapshot_download as s
root=os.environ["PRISM_DATA"];t=time.time()
def go(**k):
    for a in range(6):
        try: return s(repo_type="dataset",max_workers=6,**k)
        except Exception as e: print("retry",repr(e)[:200],flush=True);time.sleep(30)
go(repo_id="ALLSIDES/simready-scanned-objects",local_dir=f"{root}/raw/allsides",allow_patterns=["*/simready_usd/*.usd","*_lod01_albedo.png","*_lod01_roughness.png","*_lod01_metallic.png"],ignore_patterns=["*_lod00.usd"]);print("ALLSIDES A",round(time.time()-t),flush=True)
go(repo_id="ALLSIDES/ALLSIDES-Dataset-Sample",local_dir=f"{root}/raw/allsides_sample",allow_patterns=["usda/*/simready_usd/*.usd","usda/*_lod04_albedo.png","usda/*_lod04_roughness.png","usda/*_lod04_metallic.png"],ignore_patterns=["*_lod00.usd","*_lod01.usd","*_lod02.usd","*_lod03.usd"]);print("ALLSIDES B",round(time.time()-t),flush=True)
import json,urllib.request,tarfile,io,glob
r=glob.glob("prism_ref/PRISM-*")[0]
for n in json.load(open(r+"/configs/splits/object_folds.json"))["folds"]["ycb"]:
    if os.path.exists(f"{root}/raw/ycb/{n}/google_16k/textured.obj"): continue
    b=urllib.request.urlopen(f"http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/{n}_google_16k.tgz",timeout=120).read();tarfile.open(fileobj=io.BytesIO(b)).extractall(f"{root}/raw/ycb",filter="data")
print("YCB",round(time.time()-t),flush=True)
P
du -sh root/raw/*; for d in ycb allsides; do $PY $R/scripts/prepare_data.py --dataset $d --stages convert grid descriptors 2>&1 | grep -vE "^\s*$" | tail -4; done; echo WEIGHED_READY
