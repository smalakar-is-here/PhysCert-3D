"""H200: image features for XDen-1K. Resumable; reads grid.npz + views + photo, never a label.
Writes per object, in feat/<id>.npz:
  idx_s, lift_s, nvis_s   PRISM inputs (all surface voxels) -> only for the PRISM rerun (track S)
  idx_e, lift_e, nvis_e   exterior surface voxels only (track E, our model)
  render, photo           2176-d global embeddings (SigLIP + mean DINOv2 patch token)
DINOv2-L replaces the gated DINOv3-L (amendment X1)."""
import os, sys, glob, time
import numpy as np, torch
from PIL import Image
from scipy import ndimage
sys.path.insert(0, sys.argv[1])                       # PRISM source
from prism.preprocessing.encoders import ImageEncoders, photo_embedding
from prism.preprocessing import lifting
H = "hf/hub/"
def snap(r): return glob.glob(H + "models--" + r.replace("/", "--") + "/snapshots/*")[0]
enc = ImageEncoders(snap("google/siglip-so400m-patch14-384"), snap("facebook/dinov2-large"), device="cuda", dino_size=448)
_tok = enc.dino_patch_tokens
def tokens(images):                                   # one encoder pass per object, reused by both liftings
    key = tuple(id(i) for i in images)
    if tokens.key != key: tokens.key, tokens.val = key, _tok(images)
    return tokens.val
tokens.key = None; enc.dino_patch_tokens = tokens
CROSS = ndimage.generate_binary_structure(3, 3)
def exterior(grid):
    """Surface voxels that touch the outside (26-neighbourhood) of the filled solid."""
    solid = ndimage.binary_fill_holes(grid["solid"])
    return solid & ndimage.binary_dilation(~solid, CROSS)
os.makedirs("feat", exist_ok=True)
while True:
    ids = sorted((d for d in os.listdir("obj") if os.path.exists(f"obj/{d}/views/v09.jpg") and os.path.exists(f"obj/{d}/grid.npz")
                  and not os.path.exists(f"feat/{d}.npz")), key=int)
    for n, i in enumerate(ids):
        t = time.time()
        with np.load(f"obj/{i}/grid.npz") as z: g = {k: z[k] for k in z.files}
        im = [Image.open(f"obj/{i}/views/v{k:02d}.jpg").convert("RGB") for k in range(10)]
        out = {"render": enc.global_embedding(im)}
        s = lifting.lift_features(g, im, enc); e = lifting.lift_features({**g, "surf": exterior(g)}, im, enc)
        out.update(idx_s=s["idx"], lift_s=s["feat"], nvis_s=s["nvis"], idx_e=e["idx"], lift_e=e["feat"], nvis_e=e["nvis"])
        if os.path.exists(f"photo/{i}.jpg"): out["photo"] = photo_embedding(enc, Image.open(f"photo/{i}.jpg"))
        np.savez(f"feat/tmp_{i}.npz", **out); os.replace(f"feat/tmp_{i}.npz", f"feat/{i}.npz")
        if n % 25 == 0: print(i, n, len(ids), round(time.time() - t, 2), "s", len(s["idx"]), len(e["idx"]), flush=True)
    if os.path.exists("obj/ALL_SENT") and not ids: break
    time.sleep(10)
print("FEAT_DONE", len(glob.glob("feat/[0-9]*.npz")), flush=True)
