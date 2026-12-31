"""sideview.py: does a side view remove the excess hull height? Run in ~/physcert3d_paper2/blind.
STATUS: POST HOC question (asked after the image-only and support-plane results), PLANNED test. RULES, FIXED 2026-12-24 BEFORE ANY RESULT:
 1. Extra calibrated views are appended to the unchanged 12- and 30-view rigs: same renderer, intrinsics, radius and look-at point (box centre).
      L1  one view at elevation 0, azimuth 20 deg            L4  four views at elevation 0, azimuths 20, 110, 200, 290 deg   (PRIMARY ARM)
      E10 four views at elevation 10 deg, same azimuths      C45 four views at elevation 45 deg, same azimuths (CONTROL: more views, no side view)
    Azimuths avoid the CAD axes. The search box is recomputed from the silhouettes of all views of the arm (make_boxes.py, unchanged).
 2. All 45 objects x 2 rigs x 4 arms = 360 visual hull jobs, seed 42, settings unchanged. A failed job counts as not passing.
 3. Score: CoM <= 5% L and d_LE <= .25 on unit-mass inertia (primary, specific_inertia.py); the raw full-tensor version is reported beside it.
 4. PRIMARY: L4 passes of 90, beside silhouette 28, support plane 29, true box 34; one-sided Wilcoxon over 45 objects (mean loss of the two
    rigs) for L4 < silhouette-only and for L4 < C45. SECONDARY: medians of volume ratio, d_LE, CoM; by category; by arm.
 5. NeuS GO RULE: run NeuS with L4 and C45 (12-view rig first, seed 42; then the 30-view rig) only if L4 passes >= 34 of 90 AND more than C45.
 6. Reported whichever way it goes. No arm, threshold or setting is changed afterwards.
 TECHNICAL FIX before any result: depth files are not written (the pinned Pillow rejects 16-bit PNG); depth is not used by any arm."""
import sys, json, math, os; from pathlib import Path; from multiprocessing import Pool
import numpy as np
AZ = [20., 110., 200., 290.]; ARMS = dict(L1=[(0., 20.)], L4=[(0., a) for a in AZ], E10=[(10., a) for a in AZ], C45=[(45., a) for a in AZ]); H = Path(__file__).resolve().parent; BASE = H / "data/track_b_renders"; OUT = H / "side"
def render(o):
    from PIL import Image
    from physcert3d.data.track_b_cad_generator import TrackBCADGenerator, CameraPose, CameraRig
    from physcert3d.data.track_b_renderer import SoftwareTriangleRasterizer, RenderConfig
    import dataclasses as dc
    c = TrackBCADGenerator().build_object(o); R = SoftwareTriangleRasterizer(RenderConfig(save_depth_npy=False, save_depth_png=False)); res = {}
    base = c.camera_rig_12; one = dc.replace(base, poses=[base.poses[3]], num_views=1, rig_name="chk"); v = R.render_rig(c, one)[0][0]
    d = BASE / o / "hemisphere_12"; res["mask_same"] = bool((v.mask == np.asarray(Image.open(d / "masks/view_003.png").convert("L"))).all()); res["rgb_maxdiff"] = int(np.abs(v.rgb.astype(int) - np.asarray(Image.open(d / "images/view_003.png").convert("RGB")).astype(int)).max())
    for arm, L in ARMS.items():
        P = []
        for i, (e, a) in enumerate(L):
            at = np.array(base.look_at_m); e_, a_ = math.radians(e), math.radians(a); p = at + base.radius_m * np.array([math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)])
            z = at - p; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x); C = np.eye(4); C[:3, 0], C[:3, 1], C[:3, 2], C[:3, 3] = x, y, z, p; w = np.eye(4); w[:3, :3] = C[:3, :3].T; w[:3, 3] = -C[:3, :3].T @ p
            P.append(CameraPose(view_id=900 + i, azimuth_deg=a, elevation_deg=e, radius_m=base.radius_m, position_m=p.tolist(), look_at_m=at.tolist(), c2w=C.tolist(), w2c=w.tolist()))
        x = OUT / "extra" / arm / o; R.render_rig(c, dc.replace(base, poses=P, num_views=len(P), rig_name=arm), output_dir=x); E = json.loads((x / "transforms.json").read_text())["frames"]
        for f in E: assert f["split"] == "train"
        for n in (12, 30):
            r = OUT / "renders" / arm / o / f"hemisphere_{n}"; r.mkdir(parents=True, exist_ok=True); t = json.loads((BASE / o / f"hemisphere_{n}/transforms.json").read_text())
            for s in ("images", "masks"):
                (r / s).mkdir(exist_ok=True)
                for q in [*(BASE / o / f"hemisphere_{n}" / s).glob("*.png"), *(x / s).glob("*.png")]:
                    if not (r / s / q.name).exists(): os.link(q.resolve(), r / s / q.name)
            t["frames"] += E; t["num_views"] = len(t["frames"]); (r / "transforms.json").write_text(json.dumps(t)); k = r.parent / f"rig_{n}"; k.exists() or os.symlink(f"hemisphere_{n}", k)
    return o, res
def vh(a):
    import blind_worker as W, time
    arm, o, n = a; m = len(ARMS[arm]); B = json.loads((OUT / f"boxes_{arm}.json").read_text()); W.BOXES = {f"{o}|{n + m}": B[f"{o}|{n}"]}; W.BOX.clear(); j = f"TrackB_{o}_VH-v4_{n}v_s42"; out = OUT / "vh" / arm; (out / "rows").mkdir(parents=True, exist_ok=True); t = time.time(); rec = dict(job_id=j, arm=arm)
    try: rec.update(status="COMPLETED", row=W.S._execute_track_b_or_a_job(job=dict(job_id=j, track="B", object_id=o, paradigm="VH-v4", views=n, seed=42), out_dir=out, renders_dir=OUT / "renders" / arm, track_a_dir=Path("data/fydp20"), cad_gen=W.S.TrackBCADGenerator(), device="cpu", cpu_dry_run=False))
    except Exception as e: rec.update(status="FAILED", error=repr(e))
    rec.update(box=dict(W.BOX), seconds=time.time() - t); (out / "rows" / f"{j}.json").write_text(json.dumps(rec, default=lambda x: x.item() if hasattr(x, "item") else str(x))); return arm, j, rec["status"], rec.get("error")
if __name__ == "__main__":
    c, w = sys.argv[1], int(sys.argv[2]); obj = sorted(p.name for p in BASE.iterdir() if p.is_dir())
    with Pool(w) as p:
        if c == "render": r = p.map(render, obj, chunksize=1); print("RENDER", len(r), "mask parity", sum(q["mask_same"] for _, q in r), "max rgb diff", max(q["rgb_maxdiff"] for _, q in r))
        if c == "vh": r = p.map(vh, [(a, o, n) for a in ARMS for o in obj for n in (12, 30)], chunksize=2); print("VH", sum(q[2] == "COMPLETED" for q in r), "of", len(r), [q for q in r if q[2] != "COMPLETED"][:4])
