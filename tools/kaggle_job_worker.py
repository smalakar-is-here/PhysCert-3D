"""Run an explicit list of Track B sweep jobs on a Kaggle GPU via the unmodified sweep functions
(build_sweep_manifest / execute_sweep / _execute_track_b_or_a_job / evaluator, same code as the H200 shards).
Writes <out-root>/<tag>/{full_sweep_metrics.csv, sweep_manifest.json, jobs/, kaggle_provenance.json}."""
import argparse, json, os, platform, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "phase3_tools"), str(REPO / "scripts"), str(REPO / "src")]
os.chdir(REPO)
import run_full_sweep_h200 as S  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="comma-separated job_ids")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-root", default="/kaggle/working/results")
    ap.add_argument("--time-budget-min", type=float, default=None)
    a = ap.parse_args()
    want = [x for x in a.jobs.split(",") if x]
    out = Path(a.out_root) / a.tag
    m = S.build_sweep_manifest(out, ["B"], [], [42, 100, 2027], device="cuda", resume=True, cad_dir=Path("data/track_b_cad_suite"))
    byid = {j["job_id"]: j for j in m["jobs"]}
    missing = [x for x in want if x not in byid]
    m["jobs"] = [byid[x] for x in want if x in byid]
    import torch, resource
    prov = {"compute_site": "kaggle", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "python": platform.python_version(), "tag": a.tag, "job_ids": want, "missing_job_ids": missing,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        import gsplat; prov["gsplat"] = gsplat.__version__
    except Exception as e:
        prov["gsplat"] = f"import failed: {e}"
    (out / "kaggle_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[{a.tag}] {len(m['jobs'])} jobs on {prov['gpu']} torch {prov['torch']} gsplat {prov['gsplat']}", flush=True)
    S.execute_sweep(m, out, renders_dir=Path("data/track_b_renders"), track_a_dir=Path("data/fydp20"), device="cuda",
                    time_budget_min=a.time_budget_min, cad_dir=Path("data/track_b_cad_suite"))
    prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prov["status"] = {j["job_id"]: j.get("status") for j in m["jobs"]}
    prov["errors"] = {j["job_id"]: j.get("error") for j in m["jobs"] if j.get("error")}
    prov["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0
    (out / "kaggle_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[{a.tag}] done: {sum(v == 'COMPLETED' for v in prov['status'].values())}/{len(m['jobs'])} completed, max RSS {prov['max_rss_gb']:.1f} GB", flush=True)

if __name__ == "__main__":
    main()
