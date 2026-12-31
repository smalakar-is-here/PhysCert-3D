"""Minimal read-only access to a remote zip by HTTP range requests (stdlib only)."""
import io, urllib.request, zipfile
URL = "https://uofi.box.com/shared/static/743ydh4n1xi0dj05lcyyg4evqk2n4dko.zip"
class Remote(io.RawIOBase):
    def __init__(self, url=URL, block=1 << 20):
        r = self._open(url, "bytes=0-0"); self.url = r.geturl(); self.src = url; self.size = int(r.headers["Content-Range"].split("/")[1]); self.p = 0; self.b0 = 0; self.buf = b""; self.block = block
    @staticmethod
    def _open(url, rng): return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": rng, "User-Agent": "python"}), timeout=60)
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = o if w == 0 else self.p + o if w == 1 else self.size + o; return self.p
    def read(self, n=-1):
        n = self.size - self.p if n is None or n < 0 else min(n, self.size - self.p)
        if n <= 0: return b""
        if not (self.b0 <= self.p and self.p + n <= self.b0 + len(self.buf)):
            e = min(self.size, self.p + max(n, self.block)) - 1
            for k in range(6):
                try:
                    r = self._open(self.url, f"bytes={self.p}-{e}")
                    if r.status != 206: raise OSError(f"status {r.status}")
                    self.buf = r.read(); self.b0 = self.p
                    if len(self.buf) != e - self.p + 1: raise OSError("short read")
                    break
                except Exception:
                    if k == 5: raise
                    import time; time.sleep(3 * (k + 1)); self.url = self._open(self.src, "bytes=0-0").geturl()
        o = self.p - self.b0; self.p += n; return self.buf[o:o + n]
def open_zip(url=URL): return zipfile.ZipFile(Remote(url))
