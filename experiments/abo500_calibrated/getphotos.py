"""getphotos.py: stream the public ABO small-image archive once, keep only the catalogue photos listed in photo/paths.txt (no benchmark image, no label)."""
import tarfile, urllib.request, time; from pathlib import Path
want = set(Path("photo/paths.txt").read_text().split("\n")); U = "https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-images-small.tar"; t0 = time.time(); n = k = b = 0
with urllib.request.urlopen(U, timeout=60) as r, tarfile.open(fileobj=r, mode="r|") as t, tarfile.open("photo/photos.tar.part", "w") as o:
    for m in t:
        n += 1
        if n % 20000 == 0: print(n, k, round(time.time() - t0), "s", flush=True)
        q = m.name.split("small/")[-1]
        if m.isfile() and q in want: m2 = tarfile.TarInfo(q); m2.size = m.size; o.addfile(m2, t.extractfile(m)); k += 1; b += m.size
Path("photo/photos.tar.part").rename("photo/photos.tar"); print("PHOTOS_DONE", n, k, "of", len(want), b, round(time.time() - t0), "s", flush=True)
