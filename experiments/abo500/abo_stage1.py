"""ABO-500 Mode B1 stage 1: the Track B stage-1 script unchanged (SAM2.1 + Qwen2.5-VL, same prompt, 6 views by
farthest-point sampling, greedy decoding); only the view loader differs. ABO hints/captions are not used."""
import sys, time
import numpy as np
import mode_b1_stage1 as S
from abo_common import load_scene
from rzip import open_zip
from physcert3d.physics import mode_b1_vlm as mb
Z = open_zip()
def load_views(sid):
    t = time.time(); K, v = load_scene(Z, sid); dirs = np.array([q["c2w"][:3, 2] for q in v]); pick = [0]
    while len(pick) < S.N_VIEWS:
        d = np.min([1 - dirs @ dirs[i] for i in pick], axis=0); d[pick] = -1; pick.append(int(np.argmax(d)))
    print(f"{sid} fetched in {time.time()-t:.0f}s views {[v[i]['id'] for i in pick]}", flush=True)
    return [mb.CameraView(v[i]["id"], v[i]["rgb"], K.copy(), v[i]["w2c"].copy()) for i in pick], {v[i]["id"]: v[i]["mask"] for i in pick}
S.load_views = load_views
if __name__ == "__main__": S.main()
