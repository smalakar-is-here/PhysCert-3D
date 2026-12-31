#!/usr/bin/env python3
"""Phase-3 parallel shard worker for the PhysCert-3D H200 sweep.

Calls scripts/run_full_sweep_h200.py functions unchanged, with three run-level differences:
  * each shard writes to its own out dir (no shared-manifest write races);
  * no ablation jobs (A1-A6 run once on the merged Track B CSV);
  * paradigms in LOCKED_PARADIGMS hold an exclusive file lock while on the GPU,
    so at most one such job is resident at a time across shards.
"""
import argparse, fcntl, functools, os, random, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
import run_full_sweep_h200 as S  # noqa: E402

LOCK = Path("/tmp/physcert3d_env/gpu_heavy.lock")

def _locked(fn):
    @functools.wraps(fn)
    def inner(*a, **k):
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with open(LOCK, "w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                return fn(*a, **k)
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    return inner

_TRANSIENT = ("out of memory", "CUSOLVER_STATUS_INTERNAL_ERROR", "CUBLAS_STATUS_ALLOC_FAILED", "CUBLAS_STATUS_NOT_INITIALIZED")

def _retry_on_oom(fn, tries=30):
    """Retry a job when it fails only because other shards hold the VRAM; real errors still raise."""
    @functools.wraps(fn)
    def inner(*a, **k):
        import torch
        for attempt in range(1, tries + 1):
            try:
                return fn(*a, **k)
            except Exception as exc:  # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"
                if attempt == tries or not any(t in msg for t in _TRANSIENT):
                    raise
                torch.cuda.empty_cache()
                wait = random.uniform(30, 90)
                print(f"[OOM-RETRY] attempt {attempt}/{tries} after {wait:.0f}s: {msg[:160]}", flush=True)
                time.sleep(wait)
            finally:
                torch.cuda.empty_cache()
    return inner


# --- Host-RAM admission control (scheduling only; job computation unchanged) -------------------------
_RES_DIR = Path("/tmp/physcert3d_env/ram_reservations"); _RES_DIR.mkdir(parents=True, exist_ok=True)

def _mem_avail_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    return 0.0

_BUDGET_GB = 75.0  # of the 94 GB shared host; leaves ~19 GB for other users' processes

def _need_gb(job):
    p = str(job.get("paradigm", "")); v = int(job.get("views", 30) or 30)
    if "DUSt3R" in p or "MASt3R" in p:
        return 27.0 if v >= 30 else 14.0   # measured: swin-4 30v 25.5 GB RSS
    if "2DGS" in p:
        return 12.0 if v >= 30 else 10.0   # guard v4: post-#9 host min-avail 87 GB over 1 h with 2x2DGS + probe; 27 GB peak was pre-extraction-bbox
    return 4.0

_SAFETY_GB = 10.0

def _rss_gb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return 0.0

def _others_reserved_gb(me):
    """Remaining growth headroom of other running jobs: sum(max(0, expected_peak - current_RSS))."""
    tot = 0.0
    for f in _RES_DIR.glob("*.gb"):
        try:
            pid = int(f.stem)
            if pid == me:
                continue
            os.kill(pid, 0)
            tot += max(0.0, float(f.read_text() or 0) - _rss_gb(pid))
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            try: f.unlink()
            except OSError: pass
    return tot

def _ram_guard(fn):
    """Headroom admission: start only if MemAvailable - remaining growth of running jobs - need >= _SAFETY_GB.
    Each running job publishes its expected peak; scheduling only, job computation unchanged."""
    @functools.wraps(fn)
    def w(*a, **k):
        job = k.get("job") if "job" in k else a[0]
        need = _need_gb(job); me = os.getpid(); mine = _RES_DIR / f"{me}.gb"
        last = 0.0
        while True:
            av = _mem_avail_gb(); grow = _others_reserved_gb(me); base = _rss_gb(me)
            if av - grow - max(0.0, need - base) >= _SAFETY_GB:
                mine.write_text(str(need))
                time.sleep(2)
                if _mem_avail_gb() - _others_reserved_gb(me) - max(0.0, need - base) >= _SAFETY_GB - 0.5:
                    break
                mine.unlink(missing_ok=True)
            if time.time() - last > 600:
                print(f"[RAM-GUARD] {job.get('job_id')} waits: avail {av:.1f} - growth {grow:.1f} - need {need:.0f} < {_SAFETY_GB:.0f} GB", flush=True)
                last = time.time()
            time.sleep(30 + (me % 7))
        try:
            return fn(*a, **k)
        finally:
            mine.unlink(missing_ok=True)
    return w

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--tracks", nargs="+", default=["B", "C"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2027])
    ap.add_argument("--out-root", default="results/full_sweep_h200")
    ap.add_argument("--lock-mast3r", action="store_true")
    ap.add_argument("--skip-paradigm", nargs="*", default=[],
                    help="substring(s) of paradigm names offloaded elsewhere (e.g. NeuS -> Kaggle); partition by original index is kept")
    a = ap.parse_args()
    if a.lock_mast3r:
        S.run_dust3r_mast3r = _locked(S.run_dust3r_mast3r)
    S._execute_track_b_or_a_job = _retry_on_oom(_ram_guard(S._execute_track_b_or_a_job))
    out_dir = Path(a.out_root) / f"shard_{a.shard_index}_of_{a.num_shards}"
    cad = Path("data/track_b_cad_suite")
    m = S.build_sweep_manifest(out_dir=out_dir, tracks=a.tracks, ablations=[], seeds=a.seeds,
                               device="cuda", resume=True, cad_dir=cad)
    shard_i, shard_n = a.shard_index, a.num_shards
    if a.skip_paradigm:
        keep = [j for k, j in enumerate(m["jobs"]) if k % a.num_shards == a.shard_index
                and not any(sp in str(j.get("paradigm", "")) or sp in str(j.get("job_id", "")) for sp in a.skip_paradigm)]
        print(f"[shard {a.shard_index}] skip {a.skip_paradigm}: {len(keep)} jobs kept in this shard", flush=True)
        m["jobs"] = keep
        shard_i, shard_n = 0, 1
    s = S.execute_sweep(manifest=m, out_dir=out_dir, renders_dir=Path("data/track_b_renders"),
                        track_a_dir=Path("data/fydp20"), device="cuda", cpu_dry_run=False,
                        max_jobs=None, time_budget_min=None, shard_index=shard_i,
                        num_shards=shard_n, mode_b1_csv=None, cad_dir=cad, open_meshes_dir=None)
    sys.exit(1 if s["failed_this_session"] > 0 else 0)

if __name__ == "__main__":
    main()
