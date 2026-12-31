"""mc_hull.py: Monte Carlo test of the visual hull propositions with EXACT polyhedral hulls (no voxels, no images). CPU only.
RULES, FIXED 2026-12-24 BEFORE ANY RESULT. Orthographic cameras; the hull of a convex solid is the intersection of its silhouette cylinders, computed as
a half-space intersection; volume, centroid and inertia are exact for the polyhedron. Uniform density. Fixed seeds.
 PART A (bounds, 20,000 draws). Solid: 40% elliptic prism (32-gon), 30% box, 30% random convex hull of 24 points in a slab. Horizontal radius about 1,
   thickness t/r log-uniform in [.02, 2], tilt 0. Cameras: n uniform in {4, 6, 8, 12, 20, 30}, floor phi uniform in [5, 40] deg, elevations with uniform sine
   in [phi, 75 deg], azimuths uniform. One extra camera at elevation psi uniform in [0, 30] deg, uniform azimuth. Counted violations (relative 1e-6):
     (i)   V(hull) >= A t + (2/3) pi a^3 tan(phi) for prisms with inscribed-disc radius a;
     (ii)  excess height above and below <= diam / sqrt(cot^2 psi + cot^2 phi_j) for every camera j at least 90 deg of azimuth from the extra one;
     (iii) hull centroid = solid centroid when the solid is centrally symmetric.
 PART B (camera placement, 200 draws per cell). Solids as above but t/diam fixed on a grid; cameras: the 12-view Fibonacci rig with random azimuth offset,
   plus ONE camera at psi in {none, 0, 2, 5, 10, 15, 20, 30} deg, uniform azimuth. Output per cell: fraction meeting CoM <= 5% of box diagonal and unit-mass
   d_LE <= .25, median volume ratio, median d_LE. Every cell is reported.
 TECHNICAL FIX before any full result: vertices equal to 1e-9 are merged before the convex hull; if Qhull still reports a precision error the hull is
   recomputed with option Q12 and the draw is flagged (q12). Flagged draws stay in all counts."""
import sys, json, math; from multiprocessing import Pool; import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError
T = lambda d: math.tan(math.radians(d))
Q12 = [0]
def CH(V):
    V = V[np.unique(V.round(9), axis=0, return_index=True)[1]]
    try: return V, ConvexHull(V)
    except QhullError: Q12[0] += 1; return V, ConvexHull(V, qhull_options="Qt Q12 Pp")
def props(V):
    V, h = CH(V); c0 = V[h.vertices].mean(0); X = V[h.simplices] - c0; s = np.einsum("ij,ij->i", X[:, 0], np.cross(X[:, 1], X[:, 2])); X[s < 0] = X[s < 0][:, ::-1]; v = np.abs(s) / 6; vol = v.sum(); c = (v[:, None] * X.sum(1) / 4).sum(0) / vol
    S = X.sum(1); M = np.einsum("i,ijk,ijl->kl", v, X, X) + np.einsum("i,ik,il->kl", v, S, S); M = M / 20 / vol - np.outer(c, c); return vol, c + c0, np.trace(M) * np.eye(3) - M
def dle(A, B):
    f = lambda Q: (lambda w, U: (U * np.log(w)) @ U.T)(*np.linalg.eigh(Q)); return float(np.linalg.norm(f(A) - f(B)))
def cam(e, a): e, a = np.radians(e), np.radians(a); return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
def hull(V, D):
    c = V.mean(0); H = []
    for d in D:
        x = np.cross(d, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(d, x); B = np.stack([x, y]); q = ConvexHull((V - c) @ B.T).equations; H.append(np.c_[q[:, :2] @ B, q[:, 2]])
    H = np.unique(np.concatenate(H).round(12), axis=0); return HalfspaceIntersection(H, np.zeros(3)).intersections + c
def solid(g, t):
    k = g.random(); a = None; sym = True
    if k < .4: th = np.linspace(0, 2 * np.pi, 33)[:-1]; b = g.uniform(.4, 1); P = np.c_[np.cos(th), b * np.sin(th)]; a = b * math.cos(math.pi / 32); 
    elif k < .7: b = g.uniform(.2, 1); P = np.array([[1, b], [-1, b], [-1, -b], [1, -b]]) / math.hypot(1, b); a = b / math.hypot(1, b)
    else:
        u = g.normal(size=(24, 3)); u /= np.linalg.norm(u, axis=1)[:, None]; u *= g.uniform(.6, 1, (24, 1)); u[:, 2] *= t / np.ptp(u[:, 2]); V = u; sym = False
    if a is not None: r = g.uniform(0, 2 * np.pi); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); P = P @ R; V = np.r_[np.c_[P, np.full(len(P), -t / 2)], np.c_[P, np.full(len(P), t / 2)]]
    if a is not None and k < .4:  # inscribed disc of the polygonal ellipse
        q = ConvexHull(P); a = float((-q.equations[:, 2]).min())
    return V, a, sym
def score(V, W):
    v, c, I = props(V); w, d, J = props(W); L = np.linalg.norm(np.ptp(V, axis=0)); return w / v, 100 * np.linalg.norm(d - c) / L, dle(J, I)
def partA(s):
    g = np.random.default_rng([2026, s]); r = []
    for _ in range(100):
        t = math.exp(g.uniform(math.log(.02), math.log(2))); V, a, sym = solid(g, t); n = g.choice([4, 6, 8, 12, 20, 30]); phi = g.uniform(5, 40); el = np.degrees(np.arcsin(g.uniform(math.sin(math.radians(phi)), math.sin(math.radians(75)), n))); az = g.uniform(0, 360, n); psi, ap = g.uniform(0, 30), g.uniform(0, 360)
        W0 = hull(V, [cam(*q) for q in zip(el, az)]); W1 = hull(V, [cam(*q) for q in zip(np.r_[el, psi], np.r_[az, ap])]); s0, s1 = score(V, W0), score(V, W1); vol = props(V)[0]; q = dict(t=t, n=int(n), phi=phi, psi=psi, prism=a is not None, sym=sym, vr0=s0[0], com0=s0[1], d0=s0[2], vr1=s1[0], com1=s1[1], d1=s1[2])
        if a is not None: lb = 1 + 2 / 3 * math.pi * a ** 3 * T(phi) / vol; q.update(lb=lb, bad_i=bool(s0[0] < lb * (1 - 1e-6)))
        dz = np.abs((az - ap + 180) % 360 - 180); f = dz >= 90; ex = max(W1[:, 2].max() - V[:, 2].max(), V[:, 2].min() - W1[:, 2].min())
        if f.any():
            h = V[:, :2]; dm = max(np.linalg.norm(h - p, axis=1).max() for p in h); b = min(dm / math.sqrt((1 / T(max(psi, 1e-9))) ** 2 + 1 / T(e) ** 2) for e in el[f]); q.update(ex=float(ex), hb=b, bad_ii=bool(ex > b * (1 + 1e-6) + 1e-9))
        if sym: q["bad_iii"] = bool(max(s0[1], s1[1]) > 1e-4)
        q["q12"] = Q12[0]; Q12[0] = 0; r.append(q)
    return r
TD, PS = [.02, .05, .1, .2, .3, .5, .8], [None, 0, 2, 5, 10, 15, 20, 30]
def partB(a):
    i, j = a; g = np.random.default_rng([77, i, j]); r = []; gold = 180 * (3 - 5 ** .5); s0, s1 = math.sin(math.radians(12)), math.sin(math.radians(72)); el = [math.degrees(math.asin(s0 + (k + .5) / 12 * (s1 - s0))) for k in range(12)]
    for _ in range(200):
        V = solid(g, 1.)[0]; h = V[:, :2]; dm = max(np.linalg.norm(h - p, axis=1).max() for p in h); V = V.copy(); V[:, 2] *= TD[i] * dm / np.ptp(V[:, 2]); o = g.uniform(0, 360); D = [cam(e, o + gold * k) for k, e in enumerate(el)]; u = g.uniform(0, 360)
        if PS[j] is not None: D.append(cam(PS[j], u))
        r.append(score(V, hull(V, D)))
    r = np.array(r); return dict(t_over_diam=TD[i], psi=PS[j], passed=float(((r[:, 1] <= 5) & (r[:, 2] <= .25)).mean()), vr=float(np.median(r[:, 0])), com=float(np.median(r[:, 1])), d=float(np.median(r[:, 2])))
if __name__ == "__main__":
    w = int(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    with Pool(w) as p: A = sum(p.imap_unordered(partA, range(N)), []); B = p.map(partB, [(i, j) for i in range(len(TD)) for j in range(len(PS))], chunksize=1) if N >= 200 else []
    q = lambda k: [a[k] for a in A if k in a]; S = dict(draws=len(A), checked={k: len(q(k)) for k in ("bad_i", "bad_ii", "bad_iii")}, violations={k: int(sum(q(k))) for k in ("bad_i", "bad_ii", "bad_iii")}, q12=sum(a['q12'] > 0 for a in A), tightest_i=min(a["vr0"] / a["lb"] for a in A if "lb" in a), tightest_ii=max(a["ex"] / a["hb"] for a in A if "hb" in a and a["psi"] > .5))
    json.dump(dict(summary=S, A=A, B=B), open(f"mc_hull_{N}.json", "w")); print(json.dumps(S, indent=1))
    for b in B: print(b)
