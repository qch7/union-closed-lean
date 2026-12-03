"""Self-test: Arb G_value (point evaluation, naive & AD modes) vs the independent float implementation
(indep_check_certs.py logic) at random points; also checks that AD gradients match finite differences."""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
CERTS = _os.path.join(_os.path.dirname(_HERE), "certificates", "cp19_clean_certs_0383180.npz")
import importlib.util, sys, random
import numpy as np
from flint import arb

sys.argv = ["x"]
spec = importlib.util.spec_from_file_location("s5", _os.path.join(_HERE, "arb_stage5_pointwise.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
d = m.NPZ
g = d["g"]; K = len(g)
lam = 0.836; th = 0.16; t0 = 0.332; delta = 0.3; Hc = 0.84; p = 19159 / 50000
L = 33083 / 5e7; cs = 94691 / 2e6; gt = 152303 / 1e7; chi = 36061 / 2e6


def h(x):
    x = np.asarray(x, float)
    return np.where((x <= 0) | (x >= 1), 0.0, -(x * np.log2(np.clip(x, 1e-300, 1)) + (1 - x) * np.log2(np.clip(1 - x, 1e-300, 1))))


def bases(x):
    i = int(min(max(np.searchsorted(g, x, side="right") - 1, 0), K - 2))
    if i in (32, 33):
        t = (x - g[i]) / (g[i + 1] - g[i])
    else:
        t = (float(h(x)) - float(h(g[i]))) / (float(h(g[i + 1])) - float(h(g[i])))
    El = np.zeros(K); El[i] = 1 - t; El[i + 1] = t
    Ep = El.copy()
    if i == 0:
        tp = np.sqrt(float(h(x)) / float(h(g[1]))); Ep = np.zeros(K); Ep[0] = 1 - tp; Ep[1] = tp
    return i, El, Ep


def Gfloat(name, which, x, y):
    P = d[f"{name}_P"]; S = d[f"{name}_S"]; ph = d[f"{name}_phi"]; w = d[f"{name}_w"]
    v = d[f"{name}_v"] if f"{name}_v" in d.files else np.zeros(K)
    ix, Elx, Epx = bases(x); iy, Ely, Epy = bases(y)
    hx, hy = float(h(x)), float(h(y))
    s = x + y - x * y; r = th * max(x, y) + (1 - th) * s
    Pxy = Epx @ P @ Epy; Sxy = Epx @ S @ Epy
    phx, phy = Elx @ ph, Ely @ ph; wx, wy = Elx @ w, Ely @ w; vx, vy = Elx @ v, Ely @ v
    psx = max(x - t0, 0) * hx; psy = max(y - t0, 0) * hy
    if which == 1:
        return float(h(r)) - Pxy - phx - phy
    Qv = lam * float(h(s)) + (1 - lam) * (Pxy + phx + phy) - (hx + hy) / 2 - Sxy - (p - x) * wy - (p - y) * wx
    if name == "Lfl": return Qv + L * (hx + hy) / 2
    if name == "cs": return Qv + L * (hx + hy) / 2 - cs * (psx + psy) / 2
    if name == "gt": return Qv - gt * (hx + hy) / 2 - (delta - hx) * vy - (delta - hy) * vx
    return Qv + L * (hx + hy) / 2 - chi * ((hx + hy) / 2 - Hc) - (hx - Hc) * vy - (hy - Hc) * vx


def cell(x):
    return int(min(max(np.searchsorted(g, x, side="right") - 1, 0), K - 2))


rng = random.Random(5)
worst = 0.0; worst_ad = 0.0; n = 0
for name in ("Lfl", "cs", "gt", "chi"):
    for which in (1, 2):
        for _ in range(60):
            x = rng.choice([rng.random(), 10 ** rng.uniform(-6, -1), 1 - 10 ** rng.uniform(-5, -1)])
            y = rng.choice([rng.random(), 10 ** rng.uniform(-6, -1), 1 - 10 ** rng.uniform(-5, -1)])
            x, y = min(x, y), max(x, y)
            if x <= 0 or y >= 1: continue
            i, j = cell(x), cell(y)
            if abs(x - g[i]) < 1e-12 or abs(x - g[i + 1]) < 1e-12 or abs(y - g[j]) < 1e-12 or abs(y - g[j + 1]) < 1e-12:
                continue
            va = m.G_value(name, which, arb(x), i, arb(y), j, False)
            diff = abs(float(va.mid()) - Gfloat(name, which, x, y)); worst = max(worst, diff); n += 1
            # AD gradient vs finite difference (in x)
            Xd = m.D(arb(x), arb(1), arb(0)); Yd = m.D(arb(y), arb(0), arb(1))
            gd = m.G_value(name, which, Xd, i, Yd, j, True)
            eps = 1e-7 * max(x, 1e-3) if x < 0.5 else 1e-7
            if cell(x + eps) == i and x + eps < y:
                fd = (Gfloat(name, which, x + eps, y) - Gfloat(name, which, x - eps, y)) / (2 * eps) if cell(x - eps) == i else None
                if fd is not None:
                    err = abs(float(gd.a.mid()) - fd) / (1 + abs(fd)); worst_ad = max(worst_ad, err)
print(f"{n} random points: max |Arb - float| = {worst:.3e}   max rel AD-vs-finite-difference error = {worst_ad:.3e}")
