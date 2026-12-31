import numpy as np; from pathlib import Path; z = np.load("views_bench.npz"); ids = [str(s) for s in z["ids"]]; assert len(ids) == 500
for k in ("siglip", "clip", "dino"):
    a = z[k].reshape(500, 6, -1); assert np.isfinite(a).all(); d = Path("emb") / k; d.mkdir(parents=True, exist_ok=True); [np.save(d / f"{s}.npy", a[i]) for i, s in enumerate(ids)]; print(k, a.shape, len(list(d.glob("*.npy"))))
