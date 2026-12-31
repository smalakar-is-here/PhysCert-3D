"""Run scripts/run_probe_10min.py unchanged, with MASt3R under the shared GPU-heavy lock and OOM retry on all paradigm runners."""
import sys, types
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "phase3_tools"), str(REPO / "scripts"), str(REPO / "src")]
import run_probe_10min as R
from shard_worker import _locked, _retry_on_oom, _RES_DIR, _mem_avail_gb, _others_reserved_gb
for _n in [n for n in dir(R) if n.startswith("run_") and isinstance(getattr(R, n), types.FunctionType) and getattr(R, n).__module__ != R.__name__]:
    setattr(R, _n, _retry_on_oom(getattr(R, _n)))
    print(f"[probe_locked] OOM-retry wrapped: {_n}", flush=True)
import os, time, functools
_ME = os.getpid(); _PF = _RES_DIR / f"{_ME}.gb"
def _probe_reserve(gb):
    while _mem_avail_gb() - _others_reserved_gb(_ME) - gb < 10.0:
        time.sleep(30)
    _PF.write_text(str(gb))
_probe_reserve(15.0)  # whole probe run (observed 12 GB RSS)
import atexit; atexit.register(lambda: _PF.unlink(missing_ok=True))
def _probe_ram_guard(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        _PF.unlink(missing_ok=True); _probe_reserve(30.0)
        try:
            return fn(*a, **k)
        finally:
            _PF.write_text("15.0")
    return w
R.run_dust3r_mast3r = _locked(_probe_ram_guard(R.run_dust3r_mast3r))
sys.argv = ["run_probe_10min.py", "--device", "cuda", "--renders-dir", "data/track_b_renders", "--out-dir", "results/probe_gpu"]
R.main()
