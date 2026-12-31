import numpy as np; from pathlib import Path
P = Path("photo/paths.txt").read_text().split("\n"); a = np.load("photo/siglip.npy"); z = np.load("photo_siglip_odd.npz"); assert list(z["ids"]) == P[1::2]; bad = lambda x: int((~np.isfinite(x).all(1) | (np.abs(x).sum(1) == 0)).sum()); print("before", a.shape, bad(a)); b = z["siglip"]
d = np.isfinite(a[0::2]).all(1); a[1::2] = b; print("after", bad(a), "even rows finite", int(d.sum())); np.save("photo/siglip_full.npy", a); print({k: bad(np.load(f"photo/{k}.npy")) for k in ("clip", "dino")}, "MERGE_OK")
