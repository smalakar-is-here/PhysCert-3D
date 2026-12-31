"""side_worker.py: the unmodified silhouette-box worker (blind_worker.py) on the renders and boxes of one side-view arm. Extra argument: --arm L4|C45."""
import json, sys, os; from pathlib import Path
i = sys.argv.index("--arm"); ARM = sys.argv[i + 1]; del sys.argv[i:i + 2]; H = Path(__file__).resolve().parent; m = {"L1": 1}.get(ARM, 4)
import blind_worker as W
W.BOXES = {f"{k.split('|')[0]}|{int(k.split('|')[1]) + m}": v for k, v in json.loads((H / f"side/boxes_{ARM}.json").read_text()).items()}
_x = W.S._execute_track_b_or_a_job
W.S._execute_track_b_or_a_job = lambda **k: _x(**{**k, "renders_dir": H / "side/renders" / ARM})
W.main()
