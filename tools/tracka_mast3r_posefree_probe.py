#!/usr/bin/env python3
"""Track A pose-free feasibility probe (MASt3R metric, free poses + free focals).

Question answered: do MASt3R-recovered cameras for a FYDP-20 capture make the train-view silhouettes mutually
consistent, and does a train-only visual hull predict the held-out val/test silhouettes?

Leakage contract (disclosed):
  * Poses: estimated from ALL views' RGB. To suppress the static (non-rotating) background, pixels outside the
    object's mask bounding box enlarged by BOX_MARGIN per side are set to grey. Only this coarse box (not the
    silhouette shape) of val/test masks enters pose estimation.
  * Carving: train-split masks only. Val/test masks are used only for scoring.
  * Scale: one scalar from the caliper length (audited CSV, mode-B extents) -> volume and axial CoM in mm.
Masks: rembg U2-Net + platen rule (prepare_track_a.py), mapped back to the unwarped image by inv(intrinsics_homography).
Hyper-parameters: identical to the Track B DUSt3R/MASt3R runner (512 px, conf 1.5 raw, GA init=mst, 300 iters,
cosine, lr 1e-2, complete graph if N<=16 else swin-4).
"""
from __future__ import annotations

import argparse, csv, gc, hashlib, json, math, time
from pathlib import Path

import cv2
import numpy as np
import torch

E = Path("/tmp/physcert3d_env")
SCENES = E / "data/fydp20_scenes"
RAW = E / "data/fydp20_raw"
GT_CSV = E / "data/fydp20_poses/ALL_20_TARGETS_SOTA_v4_AUDITED_METRICS.csv"
WEIGHTS = E / "weights/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
W, H = 720, 540
BOX_MARGIN = 0.25
CONF_THR_RAW = 1.5
VOX = 128


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_like_campaign(p: Path) -> np.ndarray:
    raw = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if raw.shape[0] > raw.shape[1]:
        raw = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)


def gt_row(target: str) -> dict:
    with open(GT_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["target_id"] == target:
                return r
    raise KeyError(target)


def fnum(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def render_sil(verts, faces, K, w2c):
    cam = verts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    if np.any(z <= 1e-4):
        faces = faces[np.all(z[faces] > 1e-4, axis=1)]
    uv = np.stack([K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2]], 1)
    tri = np.round(uv[faces] * 8).astype(np.int32)  # 3-bit sub-pixel
    sil = np.zeros((H, W), np.uint8)
    cv2.fillPoly(sil, list(tri), 1, lineType=cv2.LINE_8, shift=3)
    return sil.astype(bool)


def run_target(target: str, out_root: Path, device: str) -> dict:
    t0 = time.time()
    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.utils.image import load_images
    from mast3r.model import AsymmetricMASt3R
    from skimage.measure import marching_cubes

    out = out_root / target
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    tf = json.loads((SCENES / target / "transforms.json").read_text())
    frames = tf["frames"]
    views = []
    for i, fr in enumerate(frames):
        src = RAW / target / fr["source_filename"]
        assert sha(src) == fr["source_sha256"], src
        img = load_like_campaign(src)
        Hk = np.asarray(fr["intrinsics_homography"], np.float64)
        mw = cv2.imread(str(SCENES / target / fr["mask_path"]), 0)
        m = cv2.warpPerspective(mw, np.linalg.inv(Hk), (W, H), flags=cv2.INTER_NEAREST) > 127
        cover = cv2.warpPerspective(np.ones((H, W), np.uint8), np.linalg.inv(Hk), (W, H), flags=cv2.INTER_NEAREST) > 0
        border = bool(mw[0].any() or mw[-1].any() or mw[:, 0].any() or mw[:, -1].any())
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            raise RuntimeError(f"{target}: empty mask on {fr['source_filename']}")
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        mx, my = BOX_MARGIN * (x1 - x0 + 1), BOX_MARGIN * (y1 - y0 + 1)
        bx0, bx1 = int(max(0, x0 - mx)), int(min(W - 1, x1 + mx))
        by0, by1 = int(max(0, y0 - my)), int(min(H - 1, y1 + my))
        inp = np.full_like(img, 128)
        inp[by0:by1 + 1, bx0:bx1 + 1] = img[by0:by1 + 1, bx0:bx1 + 1]
        p = out / "inputs" / f"view_{i:03d}.png"
        cv2.imwrite(str(p), inp)
        views.append(dict(i=i, split=fr["split"], src=fr["source_filename"], mask=m, cover=cover,
                          mask_truncated=border, inp=str(p)))

    n = len(views)
    graph = "swin-4" if n > 16 else "complete"
    model = AsymmetricMASt3R.from_pretrained(str(WEIGHTS)).to(device)
    imgs = load_images([v["inp"] for v in views], size=512, verbose=False)
    ts = np.asarray(imgs[0]["true_shape"]).ravel()
    h512, w512 = int(ts[0]), int(ts[1])
    assert (w512, h512) == (512, 384), (w512, h512)
    pairs = make_pairs(imgs, scene_graph=graph, prefilter=None, symmetrize=True)
    output = inference(pairs, model, device, batch_size=1, verbose=False)
    del model
    for k in ("pred1", "pred2"):
        for dk in ("desc", "desc_conf"):
            output[k].pop(dk, None)
    gc.collect(); torch.cuda.empty_cache()

    def align(dev):
        sc = global_aligner(output, device=dev, mode=GlobalAlignerMode.PointCloudOptimizer)
        loss = sc.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=1e-2)
        return sc, float(loss)

    try:
        sc, loss = align(device); align_dev = device
    except torch.OutOfMemoryError:
        gc.collect(); torch.cuda.empty_cache()
        sc, loss = align("cpu"); align_dev = "cpu_fallback_after_cuda_oom"

    c2w = sc.get_im_poses().detach().cpu().numpy().astype(np.float64)
    foc = sc.get_focals().detach().cpu().numpy().ravel().astype(np.float64)
    pp = sc.get_principal_points().detach().cpu().numpy().astype(np.float64)
    pts = [p.detach().cpu().numpy() for p in sc.get_pts3d()]
    conf = [c.detach().cpu().numpy() for c in sc.get_conf()]
    thr = float(sc.conf_trf(torch.tensor(CONF_THR_RAW)))
    s = W / float(w512)
    Ks = []
    for i in range(n):
        Ks.append(np.array([[foc[i] * s, 0, pp[i, 0] * s], [0, foc[i] * s, pp[i, 1] * s], [0, 0, 1.0]]))

    # train-view foreground points -> carving box
    fg = []
    for v in views:
        if v["split"] != "train":
            continue
        m512 = cv2.resize(v["mask"].astype(np.uint8), (w512, h512), interpolation=cv2.INTER_NEAREST) > 0
        sel = m512 & (conf[v["i"]] > thr)
        fg.append(pts[v["i"]][sel])
    fg = np.concatenate(fg) if fg else np.zeros((0, 3))
    if len(fg) < 50:
        raise RuntimeError(f"{target}: only {len(fg)} confident train foreground points")
    lo, hi = np.percentile(fg, 2, 0), np.percentile(fg, 98, 0)
    ctr, half = 0.5 * (lo + hi), 0.5 * (hi - lo).max() * 1.4
    g = (np.arange(VOX) + 0.5) / VOX * 2 * half - half
    X, Y, Z = np.meshgrid(g + ctr[0], g + ctr[1], g + ctr[2], indexing="ij")
    C = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    alive = np.ones(len(C), bool)
    for v in views:
        if v["split"] != "train":
            continue
        w2c = np.linalg.inv(c2w[v["i"]]); K = Ks[v["i"]]
        cam = C @ w2c[:3, :3].T + w2c[:3, 3]; z = cam[:, 2]
        u = np.floor(K[0, 0] * cam[:, 0] / np.maximum(z, 1e-9) + K[0, 2]).astype(np.int64)
        vv = np.floor(K[1, 1] * cam[:, 1] / np.maximum(z, 1e-9) + K[1, 2]).astype(np.int64)
        inb = (z > 1e-6) & (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        keep = np.zeros(len(C), bool)
        keep[inb] = v["mask"][vv[inb], u[inb]]
        alive &= keep  # strict frustum, as VH-v4
    occ = alive.reshape(VOX, VOX, VOX)
    vox_m = 2 * half / VOX
    res = dict(target=target, n_views=n, n_train=sum(v["split"] == "train" for v in views), scene_graph=graph,
               n_pairs=len(pairs), align_device=align_dev, ga_final_loss=loss, n_occ_vox=int(occ.sum()),
               masks_truncated=int(sum(v["mask_truncated"] for v in views)),
               cam_dist_spread=float(np.std(np.linalg.norm(c2w[:, :3, 3] - ctr, axis=1)) /
                                     np.mean(np.linalg.norm(c2w[:, :3, 3] - ctr, axis=1))),
               focal_px_720=[round(float(k[0, 0]), 1) for k in Ks])
    if occ.sum() == 0:
        res.update(status="EMPTY_HULL", wall_s=time.time() - t0)
        return res
    vol = np.pad(occ.astype(np.float32), 1)
    verts, faces, _, _ = marching_cubes(vol, 0.5)
    verts = (verts - 1 + 0.5) * vox_m + (ctr - half)
    ious = {"train": [], "val": [], "test": []}
    per_view = []
    for v in views:
        w2c = np.linalg.inv(c2w[v["i"]])
        sil = render_sil(verts, faces.astype(np.int64), Ks[v["i"]], w2c)
        cv_ = v["cover"]
        a, b = sil & cv_, v["mask"] & cv_
        iou = float((a & b).sum() / max((a | b).sum(), 1))
        ious[v["split"]].append(iou)
        per_view.append(dict(view=v["i"], split=v["split"], src=v["src"], iou=round(iou, 4)))
        if v["split"] != "train":
            ov = cv2.imread(v["inp"]); ov[sil] = (0.5 * ov[sil] + [0, 0, 127]).astype(np.uint8)
            cnt, _ = cv2.findContours(v["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cnt, -1, (0, 255, 0), 1)
            cv2.imwrite(str(out / f"overlay_{v['split']}_{v['i']:03d}.jpg"), ov)

    # metric checks (single caliper scale), uniform density
    import trimesh
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    P = mesh.vertices - mesh.vertices.mean(0)
    ax = np.linalg.svd(P, full_matrices=False)[2][0]
    proj = mesh.vertices @ ax
    L_rec = float(proj.max() - proj.min())
    gt = gt_row(target)
    try:
        L_cal = max(json.loads(gt["mode_b_length_scaled_extents_mm"])) / 1000.0
    except Exception:
        L_cal = None
    res.update(L_rec_mast3r_units=L_rec, watertight=bool(mesh.is_watertight))
    if L_cal:
        k = L_cal / L_rec
        res["scale_caliper_over_mast3r"] = k
        vol_ml = abs(mesh.volume) * k ** 3 * 1e6
        res["volume_ml_caliper_scaled"] = vol_ml
        pv = fnum(gt["physical_volume_ml"])
        res["physical_volume_ml"] = pv
        res["volume_ratio"] = (vol_ml / pv) if pv else None
        b = fnum(gt["exp_balance_x_cm"])
        if b is not None and mesh.is_watertight:
            c_cm = (float(mesh.center_mass @ ax) - proj.min()) * k * 100.0
            Lc = L_cal * 100.0
            res["axial_com_cm"] = c_cm
            res["exp_balance_x_cm"] = b
            res["com_abs_err_cm_best_polarity"] = min(abs(c_cm - b), abs(Lc - c_cm - b))
    res["audited_vh_v4"] = {k_: gt.get(k_) for k_ in ("benchmark_heldout_test_mean_iou", "mode_a_volume_ratio",
                                                       "mode_b_length_scaled_volume_ratio", "com_abs_error_uniform_cm",
                                                       "train_views", "camera_mode")}
    res.update({f"iou_{k_}_mean": (float(np.mean(v_)) if v_ else None) for k_, v_ in ious.items()})
    res.update(status="OK", per_view=per_view, wall_s=time.time() - t0)
    mesh.export(out / "hull_train_only.ply")
    np.savez(out / "cameras.npz", c2w=c2w, K720=np.stack(Ks), splits=np.array([v["split"] for v in views]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--out", default="results/tracka_mast3r_posefree_probe")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42); np.random.seed(42)
    rows = []
    for t in a.targets:
        try:
            r = run_target(t, out, a.device)
        except Exception as e:  # recorded, never silently dropped
            r = dict(target=t, status=f"ERROR: {type(e).__name__}: {e}")
        r.update(execution_mode="live_gpu", gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        (out / f"{t}.json").write_text(json.dumps(r, indent=1, default=float))
        print(json.dumps({k: v for k, v in r.items() if k not in ("per_view", "focal_px_720")}, default=float), flush=True)
        rows.append(r)
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
