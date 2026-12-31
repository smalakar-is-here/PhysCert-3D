"""unpack_remb.py: merge the per-account render embeddings (npz) into remb/<encoder>/<model id>.npy (6 views x d)."""
import numpy as np, glob; from pathlib import Path; seen = {}
for f in sorted(glob.glob("remb_npz/*.npz")):
    z = np.load(f); ids = [str(s) for s in z["ids"]]; print(f, len(ids), flush=True)
    for k in ("siglip", "clip", "dino"):
        a = z[k].reshape(len(ids), 6, -1); assert np.isfinite(a).all(); d = Path("remb") / k; d.mkdir(parents=True, exist_ok=True); [np.save(d / f"{s}.npy", a[i]) for i, s in enumerate(ids)]
    for s in ids: seen[s] = 1
G = {p.stem for p in Path("rgeo").glob("*.json")}; print("REMB", len(seen), "missing", len(G - set(seen)))
