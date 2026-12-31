"""table_plane.py: visual hull with a KNOWN SUPPORT PLANE. Run in ~/physcert3d_paper2/blind.
STATUS: POST HOC. Designed 2026-12-24 after seeing that silhouette-only boxes fail (5 of 539 meshes meet both tolerances).
RULES, FIXED BEFORE ANY RESULT OF THIS TEST WAS SEEN:
 1. One change against the silhouette-box visual hull run: the box floor is the world plane z = 0, the plane the camera rig is calibrated to and
    on which all 45 objects rest. No padding below it. The other five box faces, 64^3 grid, seed, masks, views and metrics are unchanged.
    The plane is an extra input that a robot or turntable has; it is not measured from the images. No per-object CAD value is used.
 2. All 90 jobs (45 objects x 12 and 30 views). A failed job is reported and counted as not meeting the tolerances.
 3. PRIMARY: number of the 90 meshes meeting both tolerances (CoM <= 5% L and inertia distance <= 0.25, i.e. inertial_loss < 1),
    beside the silhouette box (1 of 90) and the true CAD box (32 of 90).
 4. SECONDARY: medians of inertia distance, volume ratio, CoM error, per object category; one-sided Wilcoxon over 45 objects
    (mean of the two rigs) for lower inertia distance than the silhouette box. The top of the object stays unbounded from above.
 5. Consequence: if at least 16 of 90 pass (half of the true-box count), NeuS and 2DGS reruns with the plane are worth proposing; otherwise not.
 6. Reported whichever way it goes. No threshold or setting is changed afterwards."""
import sys, json; from pathlib import Path
if sys.argv[1] == "boxes":
    B = json.loads(Path("boxes.json").read_text())
    for v in B.values(): assert v["lo"][2] < 0; v["lo"][2] = 0.0
    Path(sys.argv[2]).write_text(json.dumps(B, indent=0)); print("BOXES", len(B))
else:
    import numpy as np, pandas as pd; from scipy.stats import wilcoxon
    rd = lambda d: pd.DataFrame([dict(job_id=p.stem, status=json.loads(p.read_text())["status"], **json.loads(p.read_text()).get("row", {})) if "job_id" not in json.loads(p.read_text()).get("row", {}) else dict(status=json.loads(p.read_text())["status"], **json.loads(p.read_text())["row"]) for p in sorted(Path(d).glob("*.json"))]).set_index("job_id")
    n, s = rd(sys.argv[2]), rd("vh_silbox/rows"); t = pd.read_csv("../obs/full_sweep_metrics.csv").set_index("job_id").loc[s.index]; assert len(n) == len(s) == 90; n = n.loc[s.index]
    D = {"silhouette": s, "silhouette+table": n, "true box": t}; K = ["spd3_le_dist", "volume_ratio", "com_err_pct_L"]; print("failed", int((n.status != "COMPLETED").sum()))
    out = {k: {"pass": int((d.inertial_loss < 1).sum()), "com_ok": int((d.com_err_pct_L <= 5).sum()), "inertia_ok": int((d.spd3_le_dist <= .25).sum()), "mean_loss": float(d.inertial_loss.mean()), **{c: float(d[c].median()) for c in K}} for k, d in D.items()}
    cat = {k: d.groupby("category").agg(passed=("inertial_loss", lambda x: int((x < 1).sum())), inertia=("spd3_le_dist", "median"), vol=("volume_ratio", "median"), com=("com_err_pct_L", "median")).round(3).to_dict("index") for k, d in D.items()}
    a, b = n.groupby("object_id").spd3_le_dist.mean(), s.groupby("object_id").spd3_le_dist.mean(); p = float(wilcoxon(a, b.loc[a.index], alternative="less").pvalue)
    r = dict(primary_and_secondary=out, by_category=cat, wilcoxon_p_less=p, objects_improved=int((a < b.loc[a.index]).sum())); Path(sys.argv[3]).write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
