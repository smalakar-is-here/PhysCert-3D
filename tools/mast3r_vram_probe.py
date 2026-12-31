"""Measure live MASt3R (known-pose) peak VRAM and wall time on one rendered Track B object."""
import json, sys, time
from pathlib import Path
sys.path[:0] = ["scripts", "src"]
import torch
import run_probe_10min as R
from physcert3d.data.track_b_cad_generator import TrackBCADGenerator
from physcert3d.paradigms.runner_neus_and_dust3r import Dust3rMast3rConfig, run_dust3r_mast3r
obj_id = sys.argv[1]; views = int(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
cad = TrackBCADGenerator().build_object(obj_id)
scene, _ = R._load_rendered_scene_and_views(renders_dir=Path("data/track_b_renders"), obj_id=obj_id, cad_obj=cad, preferred_views=views)
torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
rec = run_dust3r_mast3r(scene=scene, output_dir=out, config=Dust3rMast3rConfig(pose_mode="known_pose", model_variant="mast3r"),
                        pose_mode="known_pose", model_variant="mast3r", dry_run=False, device="cuda", seed=42)
res = {"object_id": obj_id, "views": views, "wall_time_s": time.perf_counter() - t0,
       "torch_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
       "torch_peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20, "n_vertices": int(len(rec.vertices))}
print(json.dumps(res, indent=2)); (out / "mast3r_vram_probe.json").write_text(json.dumps(res, indent=2))
