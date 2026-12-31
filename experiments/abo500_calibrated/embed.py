"""embed.py <model key>: mean and max of frozen image embeddings over the six cropped views. No labels."""
import sys, json, time, numpy as np, torch; from pathlib import Path; from PIL import Image; from transformers import AutoModel, AutoImageProcessor
M = dict(dino="facebook/dinov2-base", clip="openai/clip-vit-large-patch14", siglip="google/siglip-so400m-patch14-384")
k = sys.argv[1]; torch.set_num_threads(int(sys.argv[2])); P = AutoImageProcessor.from_pretrained(M[k]); N = AutoModel.from_pretrained(M[k]).eval(); D = Path("emb") / k; D.mkdir(parents=True, exist_ok=True); t = time.time(); n = 0; idle = 0
while idle < 40:
    S = [g.stem for g in sorted(Path("geo").glob("*.json")) if not (D / f"{g.stem}.npy").exists()]
    if not S:
        if len(list(Path("geo").glob("*.json"))) >= 500: break
        time.sleep(30); idle += 1; continue
    idle = 0
    for s in S:
        I = [Image.open(Path("views") / s / f"{i}.png").convert("RGB") for i in range(6)]
        with torch.inference_mode():
            x = P(images=I, return_tensors="pt"); e = N(**x).pooler_output if k == "dino" else N.get_image_features(**x); e = e if torch.is_tensor(e) else e.pooler_output
        np.save(D / f"{s}.npy", e.float().numpy()); n += 1
        if n % 25 == 1: print(n, e.shape, round((time.time() - t) / n, 2), "s/scene", flush=True)
print("EMB_DONE", k, len(list(D.glob("*.npy"))), flush=True)
