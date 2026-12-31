"""vlm.py: frozen Qwen3-VL answers for the 500 ABO scenes (feature set Q). Input: six rendered views and the size of the image hull. No labels, no catalogue text.
Two fixed prompts, greedy decoding. Numbers are parsed; missing values stay missing."""
import json, os, re, sys, time, glob; from pathlib import Path; import torch; from PIL import Image; from transformers import AutoProcessor, AutoModelForImageTextToText
M = "Qwen/Qwen3-VL-8B-Instruct"; IN = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True); ids = sorted(p.stem for p in (IN / "geo").glob("*.json")) if sys.argv[3] == "all" else sys.argv[3].split(","); BUD = float(sys.argv[4]) * 60; T0 = time.time()
P = AutoProcessor.from_pretrained(M); from transformers import BitsAndBytesConfig; N = AutoModelForImageTextToText.from_pretrained(M, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16), device_map={"": 0}).eval()
A = """These are six views of one product from an online store. Its measured overall size is about {a:.1f} x {b:.1f} x {c:.1f} cm (longest to shortest side). The smallest solid shape that explains the views has a volume of about {v:.2f} litres; the real product may be hollow, padded or an open frame.
Estimate the real weight of the product. Think about what it is, its materials, wall or board thickness, and typical retail weights of such products of this size.
Answer with JSON only: {{"product": "...", "main_material": "...", "structure": "solid|hollow shell|panel furniture|open frame|upholstered|other", "solid_fraction": <fraction 0-1 of the volume above that is material>, "material_density_kg_m3": <number>, "weight_low_kg": <number>, "weight_kg": <number>, "weight_high_kg": <number>}}"""
B = """These are six views of one product from an online store, about {a:.1f} x {b:.1f} x {c:.1f} cm in size.
Step 1: name up to four main parts with material, and estimate the weight of each part in kg from its dimensions, thickness and density. Step 2: compare with similar retail products. Keep the reasoning under 120 words.
End with one line of JSON: {{"sum_of_parts_kg": <number>, "similar_product_kg": <number>, "final_kg": <number>}}"""
def ask(I, q, n):
    m = [{"role": "user", "content": [{"type": "image", "image": x} for x in I] + [{"type": "text", "text": q}]}]; x = P.apply_chat_template(m, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(N.device)
    with torch.inference_mode(): o = N.generate(**x, max_new_tokens=n, do_sample=False)
    return P.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
def num(t, k): m = re.findall(rf'"{k}"\s*:\s*"?(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)', t); return float(m[-1]) if m else None
for n, s in enumerate(ids):
    f = OUT / f"{s}.json"
    if f.exists(): continue
    if time.time() - T0 > BUD: print("BUDGET", n, flush=True); break
    g = json.loads((IN / "geo" / f"{s}.json").read_text()); e = sorted([g["ex"] * 100, g["ey"] * 100, g["ez"] * 100], reverse=True); I = [Image.open(IN / "views" / s / f"{i}.jpg").convert("RGB").resize((320, 320), Image.LANCZOS) for i in range(6)]; d = dict(a=e[0], b=e[1], c=e[2], v=g["vol"] * 1000)
    t1 = ask(I, A.format(**d), 220); t2 = ask(I, B.format(**d), 330); f.write_text(json.dumps(dict(scene=s, a=t1, b=t2, vals={**{k: num(t1, k) for k in ("solid_fraction", "material_density_kg_m3", "weight_low_kg", "weight_kg", "weight_high_kg")}, **{k: num(t2, k) for k in ("sum_of_parts_kg", "similar_product_kg", "final_kg")}}, model=M)))
    if n % 10 == 0: print(n, round((time.time() - T0) / (n + 1), 1), "s/scene", flush=True)
print("VLM_DONE", len(list(OUT.glob("*.json"))), flush=True)
