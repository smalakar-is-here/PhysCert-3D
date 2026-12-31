"""Mode B1 stage 1: SAM2 part masks + open VLM material/density answers (live GPU).

Fixed protocol (set before any result was seen):
  * 6 views per object from the TRAIN split of hemisphere_30, chosen by greedy
    farthest-point sampling on camera direction, starting at the first train view.
  * No ground-truth depth, part labels, object names or categories are used.
  * SAM2 masks are clipped to the rendered silhouette (all known-pose methods get it)
    and made disjoint, smallest mask first.
  * VLM: greedy decoding; prompt text comes from the project's own client.
Output: one pickle per object (masks + observations) and one JSON per object.
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from physcert3d.physics import mode_b1_vlm as mb

P = Path(os.environ.get("PC3D_ROOT", "/home/suza/physcert3d_paper2"))
D = Path(os.environ.get("PC3D_B1", "/tmp/physcert3d_env/mode_b1"))
N_VIEWS, SEED = 6, 42


def load_views(oid):
    root = P / "data/track_b_renders" / oid / "hemisphere_30"
    tf = json.loads((root / "transforms.json").read_text())
    train = [f for f in tf["frames"] if f["split"] == "train"]
    dirs = np.array([np.array(f["c2w_opencv"])[:3, 2] for f in train])
    pick = [0]
    while len(pick) < N_VIEWS:
        d = np.min([1 - dirs @ dirs[i] for i in pick], axis=0)
        d[pick] = -1
        pick.append(int(np.argmax(d)))
    views, sil = [], {}
    for i in pick:
        f = train[i]
        vid = f"view_{int(f['view_id']):03d}"
        rgb = np.array(Image.open(root / f["file_path"]).convert("RGB"))
        m = np.array(Image.open(root / f["mask_path"]).convert("L")) > 127
        views.append(mb.CameraView(vid, rgb, np.array(tf["intrinsics"], float), np.array(f["w2c_opencv"], float)))
        sil[vid] = m
    return views, sil


class Sam2Parts(mb.PartMaskExtractor):
    def __init__(self, pipe, sil):
        self.pipe, self.sil = pipe, sil

    def extract_masks(self, views):
        per = {}
        for v in sorted(views, key=lambda x: x.view_id):
            sil = self.sil[v.view_id]
            ys, xs = np.nonzero(sil)
            side = int(1.2 * max(np.ptp(ys), np.ptp(xs))) + 8
            cy, cx = int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)
            y0, x0 = max(0, min(cy - side // 2, v.height - side)), max(0, min(cx - side // 2, v.width - side))
            y1, x1 = min(v.height, y0 + side), min(v.width, x0 + side)
            crop = Image.fromarray(v.image_uint8()[y0:y1, x0:x1]).resize((1024, 1024), Image.LANCZOS)
            out = self.pipe(crop, points_per_batch=32, pred_iou_thresh=0.86, stability_score_thresh=0.92)
            cand = []
            for m, s in zip(out["masks"], out["scores"]):
                m = np.asarray(m, dtype=np.uint8)
                small = np.array(Image.fromarray(m * 255).resize((x1 - x0, y1 - y0), Image.BILINEAR)) > 127
                full = np.zeros_like(sil)
                full[y0:y1, x0:x1] = small
                if full.sum() == 0 or (full & sil).sum() < 0.5 * full.sum():
                    continue  # background segment
                cand.append((full & sil, float(np.clip(float(s), 0, 1))))
            min_area = max(24, int(0.01 * sil.sum()))
            cand.sort(key=lambda t: int(t[0].sum()))
            free, parts = sil.copy(), []
            for m, s in cand:
                m = m & free
                if m.sum() >= min_area:
                    parts.append((m, s))
                    free &= ~m
            if free.sum() >= min_area:  # silhouette no SAM2 mask claimed
                parts.append((free.copy(), 0.5))
            parts.sort(key=lambda t: -int(t[0].sum()))
            per[v.view_id] = [mb.PartMask(k, v.view_id, m.astype(np.bool_), mb._mask_bbox_xyxy(m), int(m.sum()), s)
                              for k, (m, s) in enumerate(parts)]
        return mb.associate_multiview_part_ids(views, per)


class LocalQwen(mb.VLMMaterialQueryClient):
    def __init__(self, path):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, device_map="auto", max_memory={i: "10GiB" for i in range(torch.cuda.device_count())}, torch_dtype=torch.bfloat16).eval()
        assert {str(d) for d in self.model.hf_device_map.values()} <= {str(i) for i in range(torch.cuda.device_count())}, "model offloaded to CPU/disk"
        self.name = "Qwen2.5-VL-7B-Instruct-bf16"
        self.tmpl = mb.OpenAICompatibleVLMClient(api_key="unused-local")
        self.log = []

    def query_part(self, part_crop_uint8, *, part_id, view_id, mask_quality=1.0, object_context=None):
        body = self.tmpl._build_request_body("", view_id, None)
        user = body["messages"][1]["content"][0]["text"]
        schema = json.dumps(mb.VLM_MATERIAL_RESPONSE_SCHEMA)
        img = Image.fromarray(part_crop_uint8)
        k = 448 / max(img.size)
        img = img.resize((max(28, round(img.width * k)), max(28, round(img.height * k))), Image.LANCZOS)
        msgs = [{"role": "system", "content": body["messages"][0]["content"]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{user}\nJSON schema: {schema}\nReturn one JSON object only."}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=256, do_sample=False)
        raw = self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        self.log.append({"view": view_id, "part": part_id, "raw": raw})
        a, b = raw.find("{"), raw.rfind("}")
        return mb.parse_vlm_material_json(raw[a:b + 1], part_id=part_id, view_id=view_id, mask_quality=mask_quality,
                                          provider="local_transformers", model_name=self.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="*")
    ap.add_argument("--out", default=str(D / "stage1"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    from transformers import pipeline
    sam = pipeline("mask-generation", model=os.environ.get("PC3D_SAM", str(D / "sam2_hf")), device=0, torch_dtype=torch.float32)
    vlm = LocalQwen(os.environ.get("PC3D_QWEN", str(D / "qwen25vl7b")))
    objs = a.objects or sorted(p.name for p in (P / "data/track_b_renders").iterdir() if p.is_dir())
    fails = []
    for n, oid in enumerate(objs, 1):
        if (out / f"{oid}.pkl").exists():
            print(f"[{n}/{len(objs)}] {oid} cached", flush=True); continue
        t = time.time(); vlm.log = []
        try:
            views, sil = load_views(oid)
            masks = Sam2Parts(sam, sil).extract_masks(views)
            obs = []
            for v in sorted(views, key=lambda x: x.view_id):
                for pm in masks[v.view_id]:
                    crop = mb.extract_part_crop(v.image_uint8(), pm)
                    obs.append(vlm.query_part(crop, part_id=pm.part_id, view_id=v.view_id, mask_quality=pm.sam_score))
        except Exception as e:  # recorded, never replaced by a stand-in value
            fails.append(oid); (out / f"{oid}.FAILED.json").write_text(json.dumps({"error": repr(e), "log": vlm.log}, indent=1))
            print(f"[{n}/{len(objs)}] {oid} FAILED {e!r}", flush=True); continue
        with open(out / f"{oid}.tmp", "wb") as f:
            pickle.dump({"views": views, "masks": masks, "obs": obs}, f)
        os.replace(out / f"{oid}.tmp", out / f"{oid}.pkl")
        rec = {"object_id": oid, "model": vlm.name, "views": [v.view_id for v in views], "seconds": round(time.time() - t, 1),
               "peak_vram_gb": [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())],
               "obs": [{"view": o.view_id, "part": o.part_id, "material": o.material_class, "density": o.density_kg_m3,
                        "conf": o.confidence, "hollow": o.is_hollow_suspected, "mask_q": round(o.mask_quality, 3)} for o in obs],
               "raw": vlm.log}
        (out / f"{oid}.json").write_text(json.dumps(rec, indent=1))
        s = {}
        for o in obs: s.setdefault(o.part_id, []).append(f"{o.material_class}:{o.density_kg_m3:.0f}")
        print(f"[{n}/{len(objs)}] {oid} {rec['seconds']}s vram={rec['peak_vram_gb']} {s}", flush=True)
    print("STAGE1_DONE", "failures:", fails, flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
