"""Frozen image embeddings (private). Public ABO images; no labels."""
import subprocess, sys, os, json, glob, tarfile, gzip, base64, urllib.request, numpy as np, torch
E = '"""embed_gpu.py <gpu> <n_gpus>: frozen SigLIP, CLIP and DINOv2 embeddings, one process per GPU. Reads items.json: [[key, path or tar member]...]. No labels."""\nimport sys, io, json, tarfile, time, numpy as np, torch; from PIL import Image; from transformers import AutoModel, AutoImageProcessor; from concurrent.futures import ThreadPoolExecutor\ng, G = int(sys.argv[1]), int(sys.argv[2]); J = json.load(open("/kaggle/tmp/items.json")); idx = list(range(len(J["items"])))[g::G]; t = tarfile.open(J["tar"]); by = {m.name.removeprefix("./"): m for m in t.getmembers()}; B = {i: t.extractfile(by[J["items"][i]]).read() for i in idx}; M = dict(siglip="google/siglip-so400m-patch14-384", clip="openai/clip-vit-large-patch14", dino="facebook/dinov2-base"); T0 = time.time()\ndef load(b): a = Image.open(io.BytesIO(b)).convert("RGB"); s = max(a.size); c = Image.new("RGB", (s, s), (255, 255, 255)); c.paste(a, ((s - a.width) // 2, (s - a.height) // 2)); return c\nfor k in J["enc"]:\n    P = AutoImageProcessor.from_pretrained(M[k]); N = AutoModel.from_pretrained(M[k], torch_dtype=torch.float16).eval().to(f"cuda:{g}"); o = []; bs = [idx[i:i + 48] for i in range(0, len(idx), 48)]\n    with ThreadPoolExecutor(2) as ex, torch.inference_mode():\n        f = lambda j: P(images=[load(B[i]) for i in j], return_tensors="pt")["pixel_values"]; q = [ex.submit(f, j) for j in bs[:4]]\n        for n in range(len(bs)):\n            x = q[n].result().to(f"cuda:{g}", torch.float16); q[n] = None\n            if n + 4 < len(bs): q.append(ex.submit(f, bs[n + 4]))\n            e = N(pixel_values=x).pooler_output if k == "dino" else N.get_image_features(pixel_values=x); e = e if torch.is_tensor(e) else e.pooler_output; o.append(e.float().cpu().numpy().astype(np.float16))\n    np.save(f"/kaggle/tmp/{k}_{g}.npy", np.concatenate(o)); del N; torch.cuda.empty_cache(); print(k, g, len(idx), round(time.time() - T0), "s", flush=True)\n'
B = b''
os.makedirs("/kaggle/tmp", exist_ok=True); open("/kaggle/tmp/e.py", "w").write(E); G = torch.cuda.device_count(); assert G >= 1
def go(items, tar, enc, name, ids):
    json.dump(dict(items=items, tar=tar, enc=enc), open("/kaggle/tmp/items.json", "w")); p = [subprocess.Popen([sys.executable, "/kaggle/tmp/e.py", str(g), str(G)]) for g in range(G)]; assert all(x.wait() == 0 for x in p)
    r = {}
    for k in enc:
        P = [np.load(f"/kaggle/tmp/{k}_{g}.npy") for g in range(G)]; o = np.empty((len(items), P[0].shape[1]), np.float16)
        for g in range(G): o[g::G] = P[g]
        assert np.isfinite(o).all(); r[k] = o
    np.savez(f"/kaggle/working/{name}.npz", ids=np.array(ids), **r); print("SAVED", name, {k: v.shape for k, v in r.items()}, flush=True)
T = [p for p in glob.glob("/kaggle/input/**/*.tar", recursive=True) + glob.glob("/kaggle/input/**/*.pc3d", recursive=True)]; print(T)
if not T:
    print([(d, len(f), f[:2]) for d, _, f in os.walk("/kaggle/input")][:12]); r = [d for d, _, f in os.walk("/kaggle/input") if os.path.basename(d) == "views"][0]; t = "/kaggle/tmp/bench.tar"
    with tarfile.open(t, "w") as o: o.add(r, "views")
    T = [t]
for t in T:
    m = [x.name.removeprefix("./") for x in tarfile.open(t).getmembers() if "/views/" in "/" + x.name and x.isfile()]; s = sorted({x.split("/")[-2] for x in m}); by = {(x.split("/")[-2], int(x.split("/")[-1].split(".")[0])): x for x in m}; s = [q for q in s if all((q, i) in by for i in range(6))]
    go([by[q, i] for q in s for i in range(6)], t, ["siglip", "clip", "dino"], "views_" + os.path.basename(t).split(".")[0], s)
if B:
    f = "/kaggle/tmp/i.tar"; urllib.request.urlretrieve("https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-images-small.tar", f); P = gzip.decompress(base64.b85decode(B)).decode().split("\n")[1::2]; go(["images/small/" + p for p in P], f, ["siglip"], "photo_siglip_odd", P)
print("EMB2_DONE")
