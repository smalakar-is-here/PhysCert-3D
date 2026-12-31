"""fast_spec.py <k> <n>: same quantities as specific_inertia.py for the true-box meshes, plain numpy (tetrahedron integrals), because the server caps CPU time.
Checked against the stored raw distance of every mesh. MASt3R skipped: open meshes, no tensor. Inside-out meshes: sign of the volume is flipped."""
import sys, csv, json, numpy as np
k, n = int(sys.argv[1]), int(sys.argv[2]); G = json.load(open("gt.json")); R = [r for r in csv.DictReader(open("old.csv")) if "DUSt3R" not in r["job_id"]][k::n]; out = open(f"old_{k}.csv", "w")
def lg(A): w, Q = np.linalg.eigh(A); return (Q * np.log(w)) @ Q.T
for r in R:
    b = open(r["mesh"].strip(), "rb").read(); e = b.index(b"end_header"); H = b[:e].decode().split("\n"); s = b.index(b"\n", e) + 1; assert "ascii" in H[1] and sum(h.startswith("property") for h in H) == 4, H
    nv, nf = [int(h.split()[2]) for h in H if h.startswith("element")]; a = np.fromstring(b[s:], sep=" "); assert len(a) == 3 * nv + 4 * nf; v = a[:3 * nv].reshape(-1, 3); f = a[3 * nv:].reshape(-1, 4)[:, 1:].astype(np.int64)
    o = v.mean(0); A, B, C = (v[f[:, i]] - o for i in range(3)); d = np.einsum("ij,ij->i", A, np.cross(B, C)); V = d.sum() / 6; S = A + B + C; c = (d[:, None] * S).sum(0) / 24 / V
    M = sum((X * d[:, None]).T @ X for X in (A, B, C, S)) / 120; M = (M - V * np.outer(c, c)) * np.sign(V); V = abs(V); g = G[r["object_id"]]; rho = g["m"] / g["V"]; I = rho * (np.trace(M) * np.eye(3) - M); T = np.array(g["I"])
    try: raw, sp = np.linalg.norm(lg(I) - lg(T)), np.linalg.norm(lg(I / (rho * V)) - lg(T / g["m"])); st = "ok"
    except Exception as x: raw = sp = float("nan"); st = type(x).__name__
    out.write(f'{r["job_id"]},{r["object_id"]},{raw!r},{sp!r},{100 * np.linalg.norm(c + o - np.array(g["c"])) / g["L"]!r},{V / g["V"]!r},{st}\n'.replace("np.float64(", "").replace(")", "")); out.flush()
print("FINISHED", len(R))
