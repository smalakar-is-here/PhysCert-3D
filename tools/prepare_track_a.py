#!/usr/bin/env python3
"""Prepare FYDP-20 Track A scenes (transforms.json + images + masks) on the H200 CPU.

Inputs (staged, regenerable):
  /tmp/physcert3d_env/data/fydp20_raw/<target>/          raw iPhone captures (shared Drive "FYDP Dataset")
  /tmp/physcert3d_env/data/fydp20_poses/<target>/camera_poses.json  calibrated multi-ring turntable poses
      (SOTA_10_Object_Campaign_20261117, the campaign behind p2_sota_v4_audited_metrics.csv)
  /tmp/physcert3d_env/data/fydp20_poses/PER_IMAGE_PROVENANCE_AND_SPLIT_AUDIT.csv  per-image SHA-256
Output: /tmp/physcert3d_env/data/fydp20_scenes/<target>/{transforms.json,images/,masks/,scene_provenance.json}

Image geometry replicates the campaign loader exactly (IMREAD_IGNORE_ORIENTATION, rotate portrait 90 deg CW,
INTER_AREA resize to the 4:3 processing grid); we use 720x540 (2x the calibrated 360x270 grid, K scaled x2).
Masks: rembg U2-Net (the campaign's ARGON multi-cue segmenter is not available) -> disclosed deviation.
Poses: c2w in mm, OpenCV camera axes -> metres; OpenGL transform_matrix = c2w with y,z axes negated.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

RAW = Path("/tmp/physcert3d_env/data/fydp20_raw")
POSES = Path("/tmp/physcert3d_env/data/fydp20_poses")
OUT = Path("/tmp/physcert3d_env/data/fydp20_scenes")
W, H, SCALE = 720, 540, 2.0
MM_TO_M = 1e-3


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_like_campaign(p: Path) -> np.ndarray:
    raw = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is None:
        raise IOError(p)
    if raw.shape[0] > raw.shape[1]:
        raw = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)


def clean_mask(alpha: np.ndarray) -> np.ndarray:
    m = alpha >= 128
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.05 * sizes.max()))
    return keep


def main(targets: list[str]) -> int:
    prov = {}
    with open(POSES / "PER_IMAGE_PROVENANCE_AND_SPLIT_AUDIT.csv", newline="") as f:
        for r in csv.DictReader(f):
            prov[(r["target_id"], r["filename"].lower())] = r["sha256"]
    summary = []
    for tid in targets:
        cp = json.loads((POSES / tid / "camera_poses.json").read_text())
        rawdir = RAW / tid
        files = {p.name.lower(): p for p in rawdir.rglob("*") if p.is_file()}
        out = OUT / tid
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "masks").mkdir(parents=True, exist_ok=True)
        # Per-view bundle-adjusted intrinsics differ (principal point; focal on 2x captures). Runners take one K per
        # scene, so every image is resampled to a common K with the exact pinhole homography K_c @ inv(K_i)
        # (same rotation/centre -> poses unchanged). K_c: median focal, principal point at the image centre.
        S2 = np.array([[SCALE, 1, SCALE], [1, SCALE, SCALE], [1, 1, 1]])
        Ks = [np.asarray(v["K"], dtype=float) * S2 for v in cp["views"]]
        f_c = float(np.median([k[0, 0] for k in Ks]))
        K = np.array([[f_c, 0.0, W / 2.0], [0.0, f_c, H / 2.0], [0.0, 0.0, 1.0]])
        frames, shas, fg = [], [], []
        for i, v in enumerate(cp["views"]):
            src = files[v["filename"].lower()]
            h = sha(src)
            ref = prov.get((tid, v["filename"].lower()))
            assert ref is None or ref == h, f"{tid}/{v['filename']}: sha256 {h} != provenance {ref}"
            img = load_like_campaign(src)
            Hk = K @ np.linalg.inv(Ks[i])
            img = cv2.warpPerspective(img, Hk, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            name = f"view_{i:03d}.png"
            cv2.imwrite(str(out / "images" / name), img)
            # masks/<name> is produced by the Kaggle rembg kernel and ingested with --ingest-masks
            c2w = np.asarray(v["c2w"], dtype=float)
            c2w[:3, 3] *= MM_TO_M
            gl = c2w.copy()
            gl[:3, 1:3] *= -1.0
            frames.append({
                "view_id": i, "split": v["split"], "file_path": f"images/{name}", "mask_path": f"masks/{name}",
                "source_filename": v["filename"], "source_sha256": h, "provenance_sha256_match": ref == h,
                "elevation_deg": v["elevation_deg"], "azimuth_deg": v["azimuth_deg"],
                "K_calibrated_720x540": Ks[i].tolist(), "intrinsics_homography": Hk.tolist(),
                "transform_matrix": gl.tolist(), "c2w_opencv": c2w.tolist(), "w2c_opencv": np.linalg.inv(c2w).tolist(),
            })
            shas.append(ref == h)
        tf = {
            "object_id": tid, "rig_name": cp.get("calibration_method"), "num_views": len(frames), "camera_model": "OPENCV",
            "coordinate_convention": "opengl_nerf_transform_matrix_with_opencv_c2w_w2c",
            "fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": W, "h": H,
            "camera_angle_x": float(2 * np.arctan(W / (2 * K[0, 0]))), "camera_angle_y": float(2 * np.arctan(H / (2 * K[1, 1]))),
            "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "intrinsics": K.tolist(), "depth_unit": "meters",
            "frames": frames,
        }
        (out / "transforms.json").write_text(json.dumps(tf, indent=1))
        meta = {"target": tid, "n_views": len(frames), "splits": {s: sum(f["split"] == s for f in frames) for s in ("train", "val", "test")},
                "provenance_sha256_matched": int(sum(shas)), "provenance_listed": int(sum(f["source_filename"].lower() in
                                                                                       {k[1] for k in prov if k[0] == tid} for f in frames)),
                "segmentation": "rembg u2net (deviation: campaign ARGON multi-cue segmenter unavailable)",
                "pose_source": "SOTA_10_Object_Campaign_20261117 camera_poses.json (calibrated turntable BA)",
                "image_geometry": f"{W}x{H}; per-view calibrated K (2x of 360x270) resampled to common K "
                                  f"(f={f_c:.2f}, c=centre) by exact pinhole homography",
                "focal_range_px": [float(min(k[0, 0] for k in Ks)), float(max(k[0, 0] for k in Ks))],
                "units": "metres (from mm)"}
        (out / "scene_provenance.json").write_text(json.dumps(meta, indent=1))
        summary.append(meta)
        print(json.dumps(meta), flush=True)
    return 0


PLATEN_FRAC, PLATEN_DE = 0.25, 30.0


def refine_platen(img_bgr: np.ndarray, m: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    ref = np.median(lab[m], axis=0)
    obj = m & (np.linalg.norm(lab - ref, axis=-1) > PLATEN_DE)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, k)
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, k)
    return clean_mask(obj * 255)


def ingest_masks(alpha_root: Path) -> int:
    """Threshold + clean rembg alpha mattes (alpha_root/<target>/<view>.png) into scenes/<target>/masks/."""
    for scene in sorted(OUT.iterdir()):
        src = alpha_root / scene.name
        fg, n_refined = [], 0
        for img in sorted((scene / "images").glob("*.png")):
            alpha = cv2.imread(str(src / img.name), cv2.IMREAD_GRAYSCALE)
            assert alpha is not None and alpha.shape == (H, W), (scene.name, img.name)
            m = clean_mask(alpha)
            if m.mean() > PLATEN_FRAC:  # rembg kept the whole turntable platen (top-down views): split object from it
                m = refine_platen(cv2.imread(str(img)), m)
                n_refined += 1
            cv2.imwrite(str(scene / "masks" / img.name), (m * 255).astype(np.uint8))
            fg.append(float(m.mean()))
        meta = json.loads((scene / "scene_provenance.json").read_text())
        meta.update({"mask_fg_fraction_min": min(fg), "mask_fg_fraction_max": max(fg), "n_masks": len(fg),
                     "n_masks_platen_refined": n_refined,
                     "mask_rule": f"rembg alpha>=128, keep components >=5% of largest; if fg>{PLATEN_FRAC}: keep pixels with "
                                  f"CIELAB dE>{PLATEN_DE} from the platen median colour, open/close 5px, same component rule"})
        (scene / "scene_provenance.json").write_text(json.dumps(meta, indent=1))
        print(scene.name, len(fg), n_refined, round(min(fg), 4), round(max(fg), 4), flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--ingest-masks"]:
        sys.exit(ingest_masks(Path(sys.argv[2])))
    sys.exit(main(sys.argv[1:]))
