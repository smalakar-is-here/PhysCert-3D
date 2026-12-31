"""repair.py: the Kaggle noise kernels did not close the list of meshes before scoring, so the end of each list was lost or mixed with the previous condition.
A scored row is kept only if raw d_LE, CoM error and volume ratio equal the values stored in the job's own row file (|diff| < 1e-4; meshes are stored in 32 bit). Every other completed job is rerun
(deterministic; noise.py unchanged, same hash) and rescored; the rerun must reproduce the stored values. usage: repair.py list|merge"""
import sys, json, tarfile, io, glob, os; import numpy as np, pandas as pd
B = os.path.expanduser("~/physcert3d_paper2/bp/"); C = ["E1", "E2", "D1", "D2", "J1", "R05", "R10", "R20", "R10D2", "V128"]; H = os.path.expanduser("~/physcert3d_paper2/blind/")
def rows(c):
    R = {}
    with tarfile.open(f"{B}noise/{c}_rows.tgz") as t:
        for m in t: q = json.load(t.extractfile(m)); assert q["cond"] == c; R[f"{q['arm']}|{q['job_id']}"] = q
    assert len(R) == 360; return R
def match(q, r): v = [q["row"].get(k) for k in ("spd3_le_dist", "com_err_pct_L", "volume_ratio")]; w = [r["raw"], r["com_pct"], r["vol_ratio"]]; return all(a is not None and abs(a - b) < 1e-4 for a, b in zip(v, w))
def good(c, f):
    d = pd.read_csv(f); R = rows(c); G = {}
    for r in d.to_dict("records"):
        q = R.get(str(r["job_id"]))
        if q and q["status"] == "COMPLETED" and match(q, r): G[r["job_id"]] = r
    return R, G
if sys.argv[1] == "list":
    J = []
    for c in C:
        R, G = good(c, f"{B}noise/{c}.csv"); F = [k for k, q in R.items() if q["status"] != "COMPLETED"]; M = [k for k in R if k not in G and k not in F]; J += [(c, k) for k in M]; print(c, "kept", len(G), "failed jobs", len(F), "to rerun", len(M), "undefined tensor", sum(R[k]["row"].get("spd3_le_dist") is None for k in M))
    json.dump(J, open(B + "rerun.json", "w")); print(len(J))
else:
    os.makedirs(B + "noise_fixed", exist_ok=True); mx = 0
    N = pd.read_csv(B + "rerun_out.csv"); N[["c", "k"]] = N.job_id.str.split("|", n=1, expand=True)
    for c in C:
        R, G = good(c, f"{B}noise/{c}.csv"); L = []
        for k, q in R.items():
            if q["status"] != "COMPLETED": L.append(dict(job_id=k, object_id=q["object_id"], status="job failed")); continue
            if k in G: L.append(G[k]); continue
            r = N[(N.c == c) & (N.k == k)]; assert len(r) == 1, (c, k); r = r.iloc[0].to_dict()
            s = q["row"].get("spd3_le_dist"); undefined = s is None or s != s   # empty mesh: tensor undefined in both, loss 1 by rule 3
            assert (undefined and r["raw"] != r["raw"]) or match(q, r), (c, k, r)
            L.append(dict(job_id=k, **{x: r[x] for x in ("object_id", "raw", "specific", "com_pct", "vol_ratio", "status")}))
        pd.DataFrame(L)[["job_id", "object_id", "raw", "specific", "com_pct", "vol_ratio", "status"]].to_csv(f"{B}noise_fixed/{c}.csv", index=False); print(c, len(L))
