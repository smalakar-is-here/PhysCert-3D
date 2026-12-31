"""Run a slice of the Track B NeuS-facto jobs on a Kaggle GPU via the unmodified sweep functions.
Same build_sweep_manifest / execute_sweep / _execute_track_b_or_a_job / metric code as the H200 shards.
Writes slot_<k>_of_<N>/{full_sweep_metrics.csv, sweep_manifest.json, jobs/, kaggle_provenance.json}."""
import argparse, json, os, platform, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "phase3_tools"), str(REPO / "scripts"), str(REPO / "src")]
os.chdir(REPO)
import run_full_sweep_h200 as S  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, required=True)
    ap.add_argument("--num-slots", type=int, required=True)
    ap.add_argument("--out-root", default="/kaggle/working/results")
    ap.add_argument("--only-job", default=None)
    ap.add_argument("--time-budget-min", type=float, default=None)
    a = ap.parse_args()
    out = Path(a.out_root) / f"slot_{a.slot}_of_{a.num_slots}"
    m = S.build_sweep_manifest(out, ["B"], [], [42, 100, 2027], device="cuda", resume=True, cad_dir=Path("data/track_b_cad_suite"))
    neus = [j for j in m["jobs"] if "NeuS" in str(j.get("paradigm", ""))]
    mine = [j for j in neus if j["job_id"] == a.only_job] if a.only_job else [j for i, j in enumerate(neus) if i % a.num_slots == a.slot]
    m["jobs"] = mine
    import torch
    prov = {"compute_site": "kaggle", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "python": platform.python_version(), "slot": a.slot, "num_slots": a.num_slots, "n_neus_total": len(neus),
            "job_ids": [j["job_id"] for j in mine], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "kaggle_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[slot {a.slot}/{a.num_slots}] {len(mine)} NeuS jobs on {prov['gpu']}", flush=True)
    S.execute_sweep(m, out, renders_dir=Path("data/track_b_renders"), track_a_dir=Path("data/fydp20"), device="cuda",
                    time_budget_min=a.time_budget_min, cad_dir=Path("data/track_b_cad_suite"))
    prov["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prov["status"] = {j["job_id"]: j.get("status") for j in m["jobs"]}
    (out / "kaggle_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[slot {a.slot}] done: {sum(v == 'COMPLETED' for v in prov['status'].values())}/{len(mine)} completed", flush=True)

if __name__ == "__main__":
    main()
