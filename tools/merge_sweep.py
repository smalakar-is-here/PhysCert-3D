"""Merge Track B sweep rows (H200 shards + Kaggle NeuS + Kaggle 2DGS) into results/full_sweep_h200/full_sweep_metrics.csv.
Rules (pre-registered in audits/PHASE3_CODE_PATCHES.md): dedupe by job_id, H200 row wins on duplicates; Kaggle rows carry
compute_site=kaggle_Tesla_T4; values are copied verbatim (no recomputation)."""
import csv, glob, hashlib, json, math, os, shutil, collections, datetime

R = "results/full_sweep_h200"
OUT = f"{R}/full_sweep_metrics.csv"
SRC_DIR = f"{R}/merge_sources"
H200_SITE = "h200_NVIDIA_H200_MIG_1g.18gb"
K_SITE = "kaggle_Tesla_T4"
PATCH7_NAN_OK = {"com_err_mm", "com_err_pct_L", "com_err_norm_rg", "spd3_le_dist", "grasp_torque_err_nm"}
assert not os.path.exists(OUT), f"{OUT} already exists; refusing to overwrite"


def rd(f):
    with open(f, newline="") as h:
        r = csv.DictReader(h)
        return r.fieldnames, list(r)


base_hdr, _ = rd(f"{R}/shard_0_of_4/full_sweep_metrics.csv")
rows_by_src = []
for i in range(4):
    f = f"{R}/shard_{i}_of_4/full_sweep_metrics.csv"
    h, rows = rd(f)
    assert h == base_hdr, f
    for r in rows:
        r.update(compute_site=H200_SITE, source=f"h200_shard_{i}_of_4")
    rows_by_src.append(("h200", rows))
neus_f = f"{R}/kaggle_neus_metrics.csv"
h, rows = rd(neus_f)
for r in rows:
    r["source"] = "kaggle_neus:" + r.get("kaggle_kernel", "")
    assert r["compute_site"] == K_SITE, r["compute_site"]
rows_by_src.append(("kaggle", rows))
k2 = sorted(glob.glob("/tmp/physcert3d_env/live/results/kaggle_2dgs_p9/*/results/*/full_sweep_metrics.csv"))
k2rows = []
for f in k2:
    h, rows = rd(f)
    assert h == base_hdr, f
    kern = f.split("/kaggle_2dgs_p9/")[1].split("/")[0].replace("__", "/")
    for r in rows:
        r.update(compute_site=K_SITE, source="kaggle_2dgs:" + kern)
    k2rows += rows
rows_by_src.append(("kaggle", k2rows))

merged, dropped = {}, []
for site, rows in rows_by_src:  # H200 sources first -> H200 wins
    for r in rows:
        j = r["job_id"]
        if j in merged:
            dropped.append({"job_id": j, "kept": merged[j]["source"], "dropped": r["source"]})
            continue
        merged[j] = r

hdr = base_hdr + ["compute_site", "source"]
out_rows = [{k: r.get(k, "") for k in hdr} for r in sorted(merged.values(), key=lambda r: r["job_id"])]

# integrity checks
probs = []
for r in out_rows:
    if r["execution_mode"] != "live_gpu" or r["data_provenance"] != "live_gpu":
        probs.append(("mode", r["job_id"], r["execution_mode"], r["data_provenance"]))
    for k in base_hdr:
        v = r[k].strip().lower()
        if any(t in v for t in ("dry", "synthetic", "mock", "proxy")):
            probs.append(("token", r["job_id"], k, r[k]))
    wt = r["watertight"].strip().lower() == "true"
    for k in ("volume_m3", "iou", "edge_f1", "inertial_loss") + tuple(PATCH7_NAN_OK):
        v = r[k].strip()
        bad = v == "" or v.lower() == "nan" or (v.lower() in ("inf", "-inf"))
        if bad and (wt or k not in PATCH7_NAN_OK):
            probs.append(("missing/nan", r["job_id"], k, v, "watertight" if wt else "T0"))
cnt = collections.Counter((r["track"], r["paradigm"], r["compute_site"]) for r in out_rows)
print("merged rows:", len(out_rows))
for k, v in sorted(cnt.items()):
    print("  ", k, v)
print("duplicates resolved (H200 kept):", json.dumps(dropped))
print("integrity problems:", len(probs))
for p in probs[:20]:
    print("  ", p)
if probs:
    raise SystemExit("integrity check failed -> merged CSV NOT written")

with open(OUT, "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=hdr)
    w.writeheader()
    w.writerows(out_rows)
os.makedirs(SRC_DIR, exist_ok=True)
shutil.move(neus_f, f"{SRC_DIR}/kaggle_neus_metrics.csv")  # moved (not deleted) so it is not double-counted by dir globs
sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
json.dump({"created_utc": datetime.datetime.utcnow().isoformat() + "Z", "rows": len(out_rows), "sha256": sha,
           "counts": {"|".join(k): v for k, v in cnt.items()}, "duplicates_resolved_h200_kept": dropped,
           "sources": {"h200_shards": [f"{R}/shard_{i}_of_4/full_sweep_metrics.csv" for i in range(4)],
                       "kaggle_neus": f"{SRC_DIR}/kaggle_neus_metrics.csv", "kaggle_2dgs": k2},
           "rule": "dedupe by job_id, H200 row wins; values copied verbatim"},
          open(f"{R}/merge_provenance.json", "w"), indent=1)
print("written", OUT, "sha256", sha)

