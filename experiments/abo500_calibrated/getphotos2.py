"""getphotos2.py: the same photos as getphotos.py, fetched one by one over 48 connections."""
import http.client, threading, queue, tarfile, io, time, pandas as pd; from pathlib import Path
L = sorted(set(pd.read_csv("cat_tune.csv", keep_default_na=False).path)); q = queue.Queue(); [q.put(p) for p in L]; H = "amazon-berkeley-objects.s3.amazonaws.com"; o = tarfile.open("photo/photos2.tar.part", "w"); K = threading.Lock(); n = [0, 0]; t0 = time.time(); bad = []
def w():
    c = http.client.HTTPSConnection(H, timeout=30)
    while True:
        try: p = q.get_nowait()
        except queue.Empty: return
        for k in range(5):
            try:
                c.request("GET", "/images/small/" + p); r = c.getresponse(); b = r.read(); assert r.status == 200, r.status; break
            except Exception as e: b = None; er = repr(e); c.close(); time.sleep(.5 * k)
        with K:
            if b is None: bad.append((p, er)); continue
            m = tarfile.TarInfo(p); m.size = len(b); o.addfile(m, io.BytesIO(b)); n[0] += 1; n[1] += len(b)
            if n[0] % 2000 == 0: print(n, round(time.time() - t0), "s", flush=True)
T = [threading.Thread(target=w) for _ in range(48)]; [t.start() for t in T]; [t.join() for t in T]; o.close(); print("bad", len(bad), bad[:3]); Path("photo/photos2.tar.part").rename("photo/photos.tar"); print("PHOTOS_DONE", n, "of", len(L), round(time.time() - t0), "s", flush=True)
