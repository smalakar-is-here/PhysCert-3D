"""tune.py <seed> <A|B> [probe]: AMENDMENT_4 B. Tunes SigLIP so400m-224 with a DimMix head on catalogue products only. No benchmark label or image is read in training."""
import sys, io, json, time, tarfile, hashlib, math; from pathlib import Path; import numpy as np, pandas as pd, torch; from PIL import Image; from transformers import SiglipVisionModel; N = torch.nn; F = N.functional
seed, stage = int(sys.argv[1]), sys.argv[2]; probe = "probe" in sys.argv; torch.manual_seed(seed); torch.backends.cuda.matmul.allow_tf32 = True; T0 = time.time(); D = Path("."); BS = 64; l = lambda x: np.log(np.maximum(x, 1e-6))
def load(b, S=224): a = Image.open(io.BytesIO(b)); a.draft("RGB", (S, S)); a = a.convert("RGB"); s = max(a.size); c = Image.new("RGB", (s, s), (255, 255, 255)); c.paste(a, ((s - a.width) // 2, (s - a.height) // 2)); return np.asarray(c.resize((S, S), Image.BICUBIC))
def cache(name, items):   # items: list of tar member names -> uint8 array n,224,224,3
    f = D / f"{name}.npy"
    if not f.exists():
        t = tarfile.open(D / f"{name}.tar"); by = {m.name.removeprefix("./"): m for m in t.getmembers()}; X = np.lib.format.open_memmap(str(f) + ".part", "w+", np.uint8, (len(items), 224, 224, 3))
        for i, p in enumerate(items): X[i] = load(t.extractfile(by[p]).read())
        X.flush(); del X; Path(str(f) + ".part").rename(f); print("cached", name, len(items), round(time.time() - T0), "s", flush=True)
    return np.load(f, mmap_mode=None if not probe else "r")
def box(C): e = np.maximum(np.sort(C[["s1", "s2", "s3"]].values.astype(float), 1), 1e-3); E = e.sum(1); V, A = e.prod(1) * .5, 1.5 * (e[:, 0] * e[:, 1] + e[:, 0] * e[:, 2] + e[:, 1] * e[:, 2]); return np.c_[l(V), l(A), l(E)], shape(V, A, E, e)
def shape(V, A, E, e): return np.c_[l(V / E**3 * 27), l(A / E**2 * 4.5), l(e[:, 0] / e[:, 2]), l(e[:, 1] / e[:, 2])]
def hull(root, L): G = pd.DataFrame([json.loads((D / root / f"{s}.json").read_text()) for s in L]); e = np.sort(G[["ex", "ey", "ez"]].values, 1); V, A = np.maximum(G.vol.values, 1e-9), np.maximum(G.area.values, 1e-9); return np.c_[l(V), l(A), l(e.sum(1))], shape(V, A, e.sum(1), e)
class Net(N.Module):
    def __init__(s):
        super().__init__(); s.v = SiglipVisionModel.from_pretrained("google/siglip-so400m-patch14-224", torch_dtype=torch.float32); B = s.v.vision_model.encoder.layers
        for p in s.v.parameters(): p.requires_grad = False
        for m in list(B[-12:]) + [s.v.vision_model.post_layernorm, s.v.vision_model.head]:
            for p in m.parameters(): p.requires_grad = True
        s.f = N.Sequential(N.LayerNorm(1152), N.Dropout(.1), N.Linear(1152, 256), N.GELU()); s.sh = N.Sequential(N.Linear(4, 64), N.GELU(), N.Linear(64, 64)); s.sz = N.Sequential(N.Linear(3, 32), N.GELU(), N.Linear(32, 32)); s.tr = N.Sequential(N.LayerNorm(352), N.Dropout(.2), N.Linear(352, 256), N.GELU()); s.pi, s.co = N.Linear(256, 3), N.Linear(256, 3)
        s.register_buffer("lo", torch.log(torch.tensor([5., .02, .005]))); s.register_buffer("hi", torch.log(torch.tensor([9000., 300., 100.]))); N.init.zeros_(s.pi.weight); N.init.zeros_(s.co.weight)
    def forward(s, x, m, g):
        with torch.autocast("cuda", torch.bfloat16): h = s.v(pixel_values=x).pooler_output
        t = s.tr(torch.cat([s.f(h.float()), s.sh(g / 2), s.sz((m - m.new_tensor([-4., .5, .5])) / 2)], 1)); lp = torch.log_softmax(s.pi(t), 1); return torch.logsumexp(lp + s.lo + (s.hi - s.lo) * torch.sigmoid(s.co(t)) + m, 1), lp.exp()
def px(a, aug):
    x = torch.from_numpy(a).cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 127.5 - 1
    if aug:
        b = len(x); s = 1 + .15 * (torch.rand(b, device="cuda") * 2 - 1); fl = torch.where(torch.rand(b, device="cuda") < .5, -1., 1.); th = torch.zeros(b, 2, 3, device="cuda"); th[:, 0, 0], th[:, 1, 1] = s * fl, s; th[:, :, 2] = (torch.rand(b, 2, device="cuda") - .5) * .1
        x = 1 - F.grid_sample(1 - x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False); x = (x * (1 + .2 * (torch.rand(b, 1, 1, 1, device="cuda") - .5)) + .2 * (torch.rand(b, 1, 1, 1, device="cuda") - .5)).clamp(-1, 1)
    return x
C = pd.read_csv(D / "cat_tune.csv", dtype=dict(path=str, grp=str), keep_default_na=False); P = cache("photos", C.path.tolist())
if stage == "cache": sys.exit()
m, g = box(C); y = l(C.kg.values); ho = np.array([int(hashlib.md5(k.encode()).hexdigest(), 16) % 20 == 0 for k in C.grp]) ; tr = np.nonzero(~ho)[0]; va = np.nonzero(ho)[0]
if probe: tr, va = tr[:1280], va[:256]
net = Net().cuda(); EP = 1 if probe else 8; R = None
if stage == "B":
    J = json.loads((D / "renders.json").read_text()); assert not set(J["mid"]) & set(J["bench"]); R = cache("renders", [f"views/{a}/{i}.jpg" for a in J["mid"] for i in range(6)]); rm, rg = hull("rgeo", J["mid"]); ry = l(np.array(J["kg"])); k_ = net.load_state_dict({n: v.float() for n, v in torch.load(D / f"tuned_A_{seed}.pt", map_location="cpu").items()}, strict=False); assert not k_.unexpected_keys and not [n for n in k_.missing_keys if dict(net.named_parameters()).get(n) is not None and dict(net.named_parameters())[n].requires_grad]; EP = 6
nr = 0 if R is None else 2 * len(ry); steps = EP * ((len(tr) + nr) // BS); hd = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("v.")]; bb = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("v.")]; k = 1. if stage == "A" else .4
o = torch.optim.AdamW([dict(params=bb, lr=2e-5 * k, weight_decay=.05), dict(params=hd, lr=1e-3 * k, weight_decay=.05)], fused=True); sc = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / (.05 * steps + 1)) * .5 * (1 + math.cos(math.pi * min(1, i / steps)))); rng = np.random.default_rng(seed)
def val():
    net.eval(); e = []
    with torch.inference_mode():
        for b in np.array_split(va, max(1, len(va) // 128)): p, _ = net(px(P[b], False), torch.tensor(m[b]).float().cuda(), torch.tensor(g[b]).float().cuda()); e.append((p.cpu().numpy() - y[b]))
    net.train(); return round(float(np.abs(np.concatenate(e)).mean()), 4)
print("rows", len(tr), "held out", len(va), "render views per epoch", nr, "steps", steps, "GB", round(torch.cuda.memory_allocated() / 2**30, 1), flush=True); net.train(); t1 = time.time(); i = 0
for ep in range(EP):
    q = [(0, a) for a in tr] + ([] if R is None else [(1, 6 * a + b) for a in range(len(ry)) for b in rng.choice(6, 2, replace=False)]); q = np.array(q)[rng.permutation(len(q))]; q = q[:len(q) // BS * BS]; tot = []
    for b in q.reshape(-1, BS, 2):
        if i >= steps: break
        a, r = b[b[:, 0] == 0, 1], b[b[:, 0] == 1, 1]; im = P[a] if not len(r) else np.concatenate([P[a], R[r]]); M_ = m[a] if not len(r) else np.concatenate([m[a], rm[r // 6]]); G_ = g[a] if not len(r) else np.concatenate([g[a], rg[r // 6]]); Y_ = y[a] if not len(r) else np.concatenate([y[a], ry[r // 6]])
        M_ = torch.tensor(M_).float().cuda() + torch.randn(len(im), 1, device="cuda") * .03 * torch.tensor([[3., 2., 1.]], device="cuda"); p, _ = net(px(im, True), M_, torch.tensor(G_).float().cuda()); L = (p - torch.tensor(Y_).float().cuda()).abs().mean(); o.zero_grad(); L.backward(); N.utils.clip_grad_norm_(bb + hd, 1.); o.step(); sc.step(); tot.append(L.detach()); i += 1
        if i % 50 == 0: print("step", i, round(float(torch.stack(tot[-50:]).mean()), 4), round(i * BS / (time.time() - t1)), "img/s", round(torch.cuda.max_memory_allocated() / 2**30, 1), "GiB", flush=True)
    print("epoch", ep, "train", round(float(torch.stack(tot).mean()), 4), "catalogue held-out ALDE", val(), round(time.time() - T0), "s", flush=True)
if not probe:
    torch.save({n: p.detach().half().cpu() for n, p in net.named_parameters() if p.requires_grad}, D / f"tuned_{stage}_{seed}.pt"); net.eval(); ids = sorted(p.stem for p in (D / "../vlm/geo").glob("*.json")); bm, bg = hull("../vlm/geo", ids); out = {}   # benchmark images are read here only, for prediction; nothing is scored
    with torch.inference_mode():
        for j, s in enumerate(ids): p, w = net(px(np.stack([load((D / f"../vlm/views/{s}/{v}.jpg").read_bytes()) for v in range(6)]), False), torch.tensor(np.repeat(bm[j:j + 1], 6, 0)).float().cuda(), torch.tensor(np.repeat(bg[j:j + 1], 6, 0)).float().cuda()); out[s] = [float(p.mean())] + w.mean(0).tolist()
    (D / f"t_{stage}_{seed}.json").write_text(json.dumps(out)); print("TUNE_DONE", stage, seed, len(out), round(time.time() - T0), "s", flush=True)
