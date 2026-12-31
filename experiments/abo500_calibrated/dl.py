import urllib.request, sys, os, time
B = "https://amazon-berkeley-objects.s3.amazonaws.com/"; os.makedirs("abo_pub", exist_ok=True)
for u in sys.argv[1:]:
    f = "abo_pub/" + u.split("/")[-1]; t = time.time()
    try:
        r = urllib.request.urlopen(B + u, timeout=60); n = int(r.headers.get("Content-Length", 0))
        with open(f + ".part", "wb") as o:
            while b := r.read(1 << 22): o.write(b)
        assert os.path.getsize(f + ".part") == n; os.replace(f + ".part", f); print("OK", f, n, round(time.time() - t), "s", flush=True)
    except Exception as e: print("ERR", u, repr(e), flush=True)
