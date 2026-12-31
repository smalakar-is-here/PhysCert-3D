"""catalog.py: table of ABO catalogue products with weight, size and photos; removes all 500 ABO-500 products and their variants (AMENDMENT_1 A, text/id/size checks).
Weights of these 500 products are dropped at reading time."""
import tarfile, gzip, json, re, io, zipfile, collections, numpy as np, pandas as pd
S = json.loads(zipfile.ZipFile("../abo500/abo_500.zip").read("abo_500/splits.json")); T = set(S["test"]) | set(S["train"] + S["val"]); DEV = set(S["train"] + S["val"]); tid = {t.split("_")[0] for t in T}; tst = {t.split("_")[0] for t in S["test"]}   # reference set = all 500 scenes
M = pd.read_csv("abo_pub/3dmodels.csv.gz").set_index("3dmodel_id"); I = pd.read_csv("abo_pub/images.csv.gz").set_index("image_id").path.to_dict()
U = {"pounds": .45359237, "kilograms": 1, "grams": .001, "ounces": .0283495231, "milligrams": 1e-6, "hundredths_pounds": .0045359237, "tons": 907.18474}
def en(v, k="value"): 
    v = v or []; e = [x for x in v if str(x.get("language_tag", "en")).startswith("en")] or v; return str(e[0].get(k, "")) if e else ""
R = []; tf = tarfile.open("abo_pub/abo-listings.tar"); units = collections.Counter()
for m in tf:
    if not m.name.endswith(".json.gz"): continue
    for l in gzip.decompress(tf.extractfile(m).read()).splitlines():
        q = json.loads(l); a = q["item_id"]; w = q.get("item_weight") or []; is_t = a in tid or q.get("3dmodel_id") in tid; kg = None
        if w and not is_t:
            n = w[0].get("normalized_value") or {}; units[w[0].get("unit")] += 1; kg = n["value"] * U.get(n.get("unit"), np.nan) if n else w[0]["value"] * U.get(w[0].get("unit"), np.nan)
        d = q.get("item_dimensions") or {}; g = [(d.get(k, {}).get("normalized_value") or {}) for k in ("width", "length", "height")]; g = [x["value"] * dict(inches=.0254).get(x.get("unit"), np.nan) if x else np.nan for x in g]
        m3 = q.get("3dmodel_id"); e = M.loc[m3, ["extent_x", "extent_y", "extent_z"]].astype(float).tolist() if m3 in M.index else [np.nan] * 3
        R.append(dict(item=a, dom=q.get("domain_name"), mid=m3, kg=kg, is_test=is_t, title=en(q.get("item_name")), mname=en(q.get("model_name")), mnum=str(((q.get("model_number") or [{}])[0]).get("value", "")), ptype=str(((q.get("product_type") or [{}])[0]).get("value", "")), brand=en(q.get("brand")), img=q.get("main_image_id"), other=";".join((q.get("other_image_id") or [])[:3]), w=g[0], l=g[1], h=g[2], ex=e[0], ey=e[1], ez=e[2]))
D = pd.DataFrame(R); print("listings", len(D), "units", units.most_common(6)); D["path"] = D.img.map(I)
s = np.sort(D[["ex", "ey", "ez"]].values, 1); s2 = np.sort(D[["w", "l", "h"]].values, 1); D[["s1", "s2", "s3"]] = np.where(np.isnan(s).any(1, keepdims=True), s2, s)
COL = set("black white grey gray red blue green brown beige navy tan silver gold ivory cream charcoal espresso walnut oak cherry natural dark light teal pink purple yellow orange taupe multi multicolor".split())
tok = lambda t: frozenset(x for x in re.findall(r"[a-z0-9]+", str(t).lower()) if x not in COL); D["tok"] = D.title.map(tok)
TT = D[D.is_test]; print("test products in listings", TT.item.nunique(), "of", len(tid), "| with 3D size", TT.ex.notna().sum())
C = D[~D.is_test & D.kg.notna() & (D.kg > .005) & (D.kg < 300) & D.path.notna() & D.s1.notna()].copy(); print("candidates with weight, size, photo", len(C)); C = C.drop_duplicates(["item"]); print("unique items", len(C))
mids = {x for x in TT.mid if x}; mn = {(b, x) for b, x in zip(TT.brand, TT.mname) if len(x) > 1}; mu = {x for x in TT.mnum if len(x) > 2}; C["v_id"] = C.mid.isin(mids) | C.item.isin(tid); C["v_name"] = [(b, x) in mn for b, x in zip(C.brand, C.mname)]; C["v_num"] = C.mnum.isin(mu)
inv = collections.defaultdict(set); tk = [t for t in TT.tok if len(t) > 2]
for i, t in enumerate(tk):
    for x in t: inv[x].add(i)
def jac(t):
    c = collections.Counter(i for x in t for i in inv.get(x, ())); return max((n / len(t | tk[i]) for i, n in c.items()), default=0)
C["jac"] = C.tok.map(jac); C["v_title"] = C.jac >= .8
a = np.log(np.maximum(C[["s1", "s2", "s3"]].values.astype(float), 1e-4)); b = np.log(np.maximum(TT[["s1", "s2", "s3"]].dropna().values.astype(float), 1e-4)); C["size_near"] = [bool((np.abs(b - x).max(1) <= np.log(1.02)).any()) for x in a]
print({k: int(C[k].sum()) for k in ("v_id", "v_name", "v_num", "v_title", "size_near")}); C["drop"] = C.v_id | C.v_name | C.v_num | C.v_title; K = C[~C["drop"]]; print("removed", int(C["drop"].sum()), "kept", len(K), "| of these with 3D model", int(K.ex.notna().sum()), "| size-near, needs image check", int(K.size_near.sum()), "| dev items", K.item.isin({x.split('_')[0] for x in DEV}).sum())
print(K.kg.describe().round(3).to_dict()); print(K.ptype.value_counts().head(25).to_dict()); K.drop(columns=["tok", "drop"]).to_pickle("catalog500.pkl"); TT.assign(test=TT.item.isin(tst) | TT.mid.isin(tst))[["item", "test", "mid", "s1", "s2", "s3", "path"]].to_pickle("catalog500_ref.pkl")
