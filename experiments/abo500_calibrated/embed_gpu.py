"""embed_gpu.py <gpu> <n_gpus>: frozen SigLIP, CLIP and DINOv2 embeddings, one process per GPU. Reads items.json: [[key, path or tar member]...]. No labels."""
import sys, io, json, tarfile, time, numpy as np, torch; from PIL import Image; from transformers import AutoModel, AutoImageProcessor; from concurrent.futures import ThreadPoolExecutor
g, G = int(sys.argv[1]), int(sys.argv[2]); J = json.load(open("/kaggle/tmp/items.json")); idx = list(range(len(J["items"])))[g::G]; t = tarfile.open(J["tar"]); by = {m.name.removeprefix("./"): m for m in t.getmembers()}; B = {i: t.extractfile(by[J["items"][i]]).read() for i in idx}; M = dict(siglip="google/siglip-so400m-patch14-384", clip="openai/clip-vit-large-patch14", dino="facebook/dinov2-base"); T0 = time.time()
def load(b): a = Image.open(io.BytesIO(b)).convert("RGB"); s = max(a.size); c = Image.new("RGB", (s, s), (255, 255, 255)); c.paste(a, ((s - a.width) // 2, (s - a.height) // 2)); return c
for k in J["enc"]:
    P = AutoImageProcessor.from_pretrained(M[k]); N = AutoModel.from_pretrained(M[k], torch_dtype=torch.float16).eval().to(f"cuda:{g}"); o = []; bs = [idx[i:i + 48] for i in range(0, len(idx), 48)]
    with ThreadPoolExecutor(2) as ex, torch.inference_mode():
        f = lambda j: P(images=[load(B[i]) for i in j], return_tensors="pt")["pixel_values"]; q = [ex.submit(f, j) for j in bs[:4]]
        for n in range(len(bs)):
            x = q[n].result().to(f"cuda:{g}", torch.float16); q[n] = None
            if n + 4 < len(bs): q.append(ex.submit(f, bs[n + 4]))
            e = N(pixel_values=x).pooler_output if k == "dino" else N.get_image_features(pixel_values=x); e = e if torch.is_tensor(e) else e.pooler_output; o.append(e.float().cpu().numpy().astype(np.float16))
    np.save(f"/kaggle/tmp/{k}_{g}.npy", np.concatenate(o)); del N; torch.cuda.empty_cache(); print(k, g, len(idx), round(time.time() - T0), "s", flush=True)
