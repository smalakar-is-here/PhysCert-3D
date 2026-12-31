import io, tarfile, sys; from pathlib import Path; from PIL import Image; from concurrent.futures import ThreadPoolExecutor
def j(p): b = io.BytesIO(); Image.open(p).convert("RGB").save(b, "JPEG", quality=93); return p, b.getvalue()
F = sorted(Path("views").glob("*/*.png")); t = tarfile.open("bench.tar", "w")
with ThreadPoolExecutor(4) as ex:
    for p, b in ex.map(j, F): i = tarfile.TarInfo(f"views/{p.parent.name}/{p.stem}.jpg"); i.size = len(b); t.addfile(i, io.BytesIO(b))
for p in sorted(Path("geo").glob("*.json")): t.add(p, f"geo/{p.name}")
t.close(); print("PACKED", len(F), file=sys.stderr)
