import sys, time, numpy as np; from pathlib import Path; from multiprocessing import Pool
from obs_features import *; from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
def one(o):
    m = TrackBCADGenerator().build_object(o).combined_mesh(); v, f = np.asarray(m.vertices), np.asarray(m.faces); L = np.linalg.norm(v.max(0) - v.min(0)); V = load_views(Path("../blind/data/track_b_renders") / o / "hemisphere_30"); c = v.mean(0); out = []
    for n, x in (("true CAD", v), ("shift 5% L", v + [.05 * L, 0, 0]), ("grow 10%", c + 1.1 * (v - c))): t = time.time(); out.append(f"{o[3:24]:22s}{n:11s} " + " ".join(f"{k}={q:.3f}" for k, q in features(x, f, V).items()) + f" {time.time()-t:.1f}s")
    return "\n".join(out)
if __name__ == "__main__":
    with Pool(6) as p:
        for l in p.imap_unordered(one, ["tb_shell_01_ceramic_mug", "tb_tool_01_steel_ruler", "tb_multi_01_claw_hammer", "tb_shell_03_ceramic_bowl", "tb_tool_09_brass_tuning_fork", "tb_multi_08_glass_carafe_lid"]): print(l, flush=True)
