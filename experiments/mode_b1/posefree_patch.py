import shutil
from pathlib import Path
W = Path("/tmp/physcert3d_env/posefree"); W.mkdir(exist_ok=True)
shutil.copytree("/home/suza/physcert3d_paper2/src", W / "src", dirs_exist_ok=True)
p = W / "src/physcert3d/paradigms/runner_neus_and_dust3r.py"; s = p.read_text()
def r(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
r('    if cfg.pose_mode == "pose_free" and not is_mock and scene_in.caliper_anchor is None:', '    if False:  # posefree copy: metric scale comes from the scoring Sim(3), no caliper')
r('''    if cfg.pose_mode == "pose_free":
        assert scene_in.caliper_anchor is not None
''', '''    _sim3 = {}
    if cfg.pose_mode == "pose_free":
        _est = scene_opt.get_im_poses().detach().cpu().numpy().astype(np.float64)
        _X, _Y = _est[:, :3, 3], np.stack([v.c2w[:3, 3] for v in train_views]).astype(np.float64)
        _mx, _my = _X.mean(0), _Y.mean(0)
        _U, _S, _Vt = np.linalg.svd((_Y - _my).T @ (_X - _mx) / len(_X))
        _E = np.diag([1.0, 1.0, np.sign(np.linalg.det(_U @ _Vt))]); _R = _U @ _E @ _Vt
        _s = float(np.trace(np.diag(_S) @ _E) / ((_X - _mx) ** 2).sum(1).mean()); _t = _my - _s * _R @ _mx
        _cams = _s * _X @ _R.T + _t
        pts_filtered = _s * pts_filtered.astype(np.float64) @ _R.T + _t
        scale_factor = _s
        _dR = [np.degrees(np.arccos(np.clip((np.trace((_R @ _est[i, :3, :3]).T @ v.c2w[:3, :3]) - 1) / 2, -1, 1))) for i, v in enumerate(train_views)]
        _f = scene_opt.get_focals().detach().cpu().numpy().ravel()
        _sim3 = {"sim3_scale": _s, "cam_ate_rmse_m": float(np.sqrt(((_cams - _Y) ** 2).sum(1).mean())), "cam_rot_err_deg_median": float(np.median(_dR)), "focal_est_mean_px": float(_f.mean())}
    if False:
        assert scene_in.caliper_anchor is not None
''')
r('    cam_positions = np.stack([v.c2w[:3, 3] for v in train_views], axis=0).astype(np.float64)\n    cres = close_mesh_spr(', '    cam_positions = _cams if cfg.pose_mode == "pose_free" else np.stack([v.c2w[:3, 3] for v in train_views], axis=0).astype(np.float64)\n    cres = close_mesh_spr(')
r('        "pose_mode": cfg.pose_mode,\n        "pose_parity_verified": cfg.pose_mode == "known_pose",\n        "gt_poses_used": cfg.pose_mode == "known_pose",\n        "train_views_used"', '        "sim3": _sim3,\n        "pose_mode": cfg.pose_mode,\n        "pose_parity_verified": cfg.pose_mode == "known_pose",\n        "gt_poses_used": cfg.pose_mode == "known_pose",\n        "train_views_used"')
compile(s, str(p), "exec"); p.write_text(s); print("PATCHED")
