"""RQ4 on Track B, same rule as abo_mass.py score(), with the silhouette-box sweep and its Mode B1 values."""
import json, pandas as pd
from physcert3d.paradigms.abo500_bridge import check_abo500_vs_inertia_correlation
out = {}
for n, b, s in (("old_true_box", "../mode_b1_vlm_metrics.csv", "../../obs/full_sweep_metrics.csv"), ("new_silhouette_box", "../../obs/final/a5/mode_b1_vlm_metrics.csv", "../../obs/final/full_sweep_metrics_obs.csv")):
    d = pd.read_csv(b); c = pd.read_csv(s).set_index("job_id"); d["ape"] = (d.mass_b1_kg.clip(.01, 100) - d.mass_gt_kg).abs() / d.mass_gt_kg * 100; d["spd"] = d.job_id.map(c.spd3_le_dist)
    o = d.groupby("object_id")[["ape", "err_b1_pct_L", "spd"]].mean(); out[n] = check_abo500_vs_inertia_correlation(o.ape, o.err_b1_pct_L, o.spd).to_dict() | {"n_mesh": len(d), "nan_spd": int(o.spd.isna().sum()), "median_ape": float(o.ape.median())}
json.dump(out, open("rq4.json", "w"), indent=1, default=str); K = ("n_objects", "n_mesh", "median_ape", "spearman_rho_com", "com_rho_ci_low", "com_rho_ci_high", "sc4_com_passed", "spearman_rho_spd3", "spd3_rho_ci_low", "spd3_rho_ci_high", "sc4_spd3_passed", "sc4_joint_passed", "nan_spd")
for n in out: print(n, {k: out[n][k] for k in K})
