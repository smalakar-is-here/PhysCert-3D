"""amz.py <category>: stream public Amazon Reviews 2023 product metadata; keep products with weight, size and photo. Benchmark ASINs are dropped here; title, size and photo
exclusion is a separate later step. DATA PREPARATION ONLY: not used in any model unless a further amendment says so before the test."""
import sys, json, re, time, gzip, urllib.request, zipfile; from pathlib import Path
c = sys.argv[1]; Path("amz").mkdir(exist_ok=True); S = json.loads(zipfile.ZipFile("../abo500/abo_500.zip").read("abo_500/splits.json")); B = {x.split("_")[0] for v in S.values() for x in v}; U = f"https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_{c}.jsonl"
WU = dict(pounds=.45359237, pound=.45359237, ounces=.0283495231, ounce=.0283495231, kilograms=1, kilogram=1, kg=1, grams=.001, gram=.001, g=.001, lbs=.45359237, lb=.45359237, oz=.0283495231); LU = dict(inches=.0254, inch=.0254, cm=.01, centimeters=.01, mm=.001, feet=.3048, m=1.)
def w(t): m = re.search(r"([\d.,]+)\s*([A-Za-z]+)", t or ""); return None if not m or m[2].lower() not in WU else float(m[1].replace(",", "").strip(".") or 0) * WU[m[2].lower()]
def d(t): x = [float(a) for a in re.findall(r"(\d+(?:\.\d+)?)", (t or "").split(";")[0])]; u = re.findall(r"\b(inches|inch|cm|centimeters|mm|feet)\b", (t or "").lower()); return None if len(x) != 3 else [a * LU[u[0] if u else "inches"] for a in x]
n = k = 0; t0 = time.time(); pos = 0; o = gzip.open(f"amz/{c}.jsonl.gz.part", "wt"); buf = b""
while True:
    try:
        r = urllib.request.urlopen(urllib.request.Request(U, headers={"Range": f"bytes={pos}-"}), timeout=60)
        while True:
            b = r.read(1 << 22)
            if not b: break
            pos += len(b); L = (buf + b).split(b"\n"); buf = L.pop()
            for l in L:
                n += 1
                if b"imensions" not in l: continue
                q = json.loads(l); e = q.get("details") or {}; e = json.loads(e) if isinstance(e, str) else e; D = e.get("Product Dimensions") or e.get("Item Dimensions LxWxH") or e.get("Item Dimensions  LxWxH") or e.get("Package Dimensions") or ""; kg = w(e.get("Item Weight")) or w(D.split(";")[1] if ";" in D else ""); z = d(D); I = q.get("images") or []; u = next((i.get("large") for i in I if i.get("variant") == "MAIN"), I[0].get("large") if I else None)
                if kg and z and u and .005 < kg < 300 and min(z) > .001 and q["parent_asin"] not in B: o.write(json.dumps(dict(a=q["parent_asin"], t=q.get("title"), b=q.get("store"), kg=kg, s=sorted(z), pack="Product Dimensions" not in e and "Item Dimensions" not in str(e.keys()), u=u, c=(q.get("categories") or [])[-2:])) + "\n"); k += 1
            if n // 100000 != (n - len(L)) // 100000: print(c, n, k, round(pos / 2**30, 2), "GB", round(time.time() - t0), "s", flush=True)
        break
    except Exception as x:
        print("retry", pos, repr(x)[:120], flush=True); time.sleep(5)
        if "416" in repr(x) or "404" in repr(x): break
o.close(); Path(f"amz/{c}.jsonl.gz.part").rename(f"amz/{c}.jsonl.gz"); print("AMZ_DONE", c, n, k, round(time.time() - t0), "s", flush=True)
