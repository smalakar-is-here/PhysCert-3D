import json,sys
from pathlib import Path
kind,acct,slug=sys.argv[1:4]; objs=sys.argv[4:]; user=json.load(open('users.json'))[acct]; A=Path('abo')
files=['rzip.py','abo_common.py']+(['abo_stage1.py'] if kind=='vlm' else ['abo_2dgs.py']); src={f:(A/f).read_text(encoding='utf8') for f in files}
if kind=='vlm': src['mode_b1_stage1.py']=Path('mode_b1_stage1.py').read_text(encoding='utf8')
head=f'''"""PhysCert-3D ABO-500 bridge, {kind} (private)."""
import glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time
OBJS = {objs!r}
SRC = {src!r}
T0 = time.time(); C = "/kaggle/tmp/code"; os.makedirs(C, exist_ok=True); O = "/kaggle/working/{kind}"; os.makedirs(O, exist_ok=True)
for k, v in SRC.items(): open(f"{{C}}/{{k}}", "w").write(v)
def sh(c):
    print(f"[{{(time.time()-T0)/60:.1f}} min] $ {{c[:150]}}", flush=True); subprocess.run(c, shell=True, check=True)
'''
vlm='''b = glob.glob("/kaggle/input/**/stage1_inputs.pc3d", recursive=True)[0]
assert hashlib.sha256(open(b, "rb").read()).hexdigest() == "798b52ba65444466d0fbfce5b5b4bba74e1440e0da420d4fe9f56b8ef5605831"
R = "/kaggle/tmp/pc3d"; os.makedirs(R, exist_ok=True); tarfile.open(b, "r:gz").extractall(R)
sh("pip install -q transformers==4.57.1 accelerate==1.7.0")
from huggingface_hub import snapshot_download
sam = snapshot_download("facebook/sam2.1-hiera-large", revision="665f8e2ad61cf5f53d65644ff27c8ee525124610", allow_patterns=["*.json", "*.safetensors"])
qwen = snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct", revision="cc594898137f460bfe9f0759e9844b3ce807cfb5")
json.dump({"sam": os.path.basename(sam), "qwen": os.path.basename(qwen), "objects": OBJS}, open(O + "/_provenance.json", "w")); sh("pip freeze > /kaggle/working/requirements.lock; nvidia-smi -L")
env = dict(os.environ, PC3D_ROOT=R, PC3D_B1="/kaggle/tmp", PC3D_SAM=sam, PC3D_QWEN=qwen, PYTHONPATH=f"{C}:{R}/src")
rc = subprocess.run([sys.executable, "-u", C + "/abo_stage1.py", "--out", O, "--objects", *OBJS], env=env).returncode
print(f"[{(time.time()-T0)/60:.1f} min] rc={rc}", flush=True); sys.exit(rc)
'''
gs='''W = "/kaggle/tmp/pc3d"; os.makedirs(W, exist_ok=True)
for n in ("physcert3d_bundle_v2.pc3d", "patch9_code.pc3d"): tarfile.open(glob.glob("/kaggle/input/**/" + n, recursive=True)[0], "r:gz").extractall(W)
assert open(W + "/src/physcert3d/paradigms/runner_2dgs_gsplat.py").read().count("PATCH9") == 2 and "Patch #11" in open(W + "/src/physcert3d/geometry/closure_and_fsvr.py").read()
print({f: hashlib.md5(open(W + "/src/physcert3d/" + f, "rb").read()).hexdigest() for f in ("paradigms/runner_2dgs_gsplat.py", "geometry/closure_and_fsvr.py")})
V = "/kaggle/tmp/venv310"; PY = V + "/bin/python"; sh("pip install -q uv"); sh(f"uv venv {V} --python 3.10 -q")
sh(f"uv pip install -q --python {PY} torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124")
sh(f"uv pip install -q --python {PY} -r {W}/requirements_h200_pins.txt {glob.glob(W + '/wheels/gsplat-*.whl')[0]}")
sh(f"uv pip freeze --python {PY} > /kaggle/working/requirements.lock; nvidia-smi -L")
ps = []
for g in (0, 1):
    if OBJS[g::2]: ps.append(subprocess.Popen([PY, "-u", C + "/abo_2dgs.py", O, *OBJS[g::2]], env=dict(os.environ, PYTHONPATH=f"{C}:{W}/src:{W}/scripts:{W}/phase3_tools", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES=str(g)), stdout=open(f"/kaggle/working/gpu{g}.log", "w"), stderr=subprocess.STDOUT))
while any(p.poll() is None for p in ps):
    time.sleep(60); print(f"[{(time.time()-T0)/60:.1f} min] done {len(glob.glob(O + '/*.json'))}/{len(OBJS)}", subprocess.run("free -m | awk '/Mem:/{print $7}'", shell=True, capture_output=True, text=True).stdout.strip(), "MiB free", flush=True)
for g in range(len(ps)): print("".join(l for l in open(f"/kaggle/working/gpu{g}.log") if "ABO2DGS" in l or "Error" in l or "FAILED" in l))
rc = max(abs(p.returncode) for p in ps); print("rc", rc, flush=True); sys.exit(rc)
'''
d=Path(f'k_abo_{kind}_{acct}'); d.mkdir(exist_ok=True); code=head+(vlm if kind=='vlm' else gs); compile(code,'run.py','exec'); (d/'run.py').write_text(code,encoding='utf8')
ds=[f'{user}/physcert3d-b1-inputs'] if kind=='vlm' else [f'{user}/physcert3d-bundle-v2',f'{user}/physcert3d-patch9-code']
(d/'kernel-metadata.json').write_text(json.dumps(dict(id=f'{user}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_internet=True,machine_shape='NvidiaTeslaT4',dataset_sources=ds,competition_sources=[],kernel_sources=[]),indent=1)); print(d)
