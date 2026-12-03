"""Independent sampling of F42(x,y) = lam*K2 + (1-lam)*h(r_theta) on [0,1]^2 (Blueprint 1.4).
lam = 1/(2(1-c42)),  theta = 5302282237/5e10,  c42 = 382885259/1e9.
Use mpmath at 40 digits around the minimiser because the margin is ~1e-11."""
import numpy as np
import mpmath as mp

mp.mp.dps = 40
c42 = mp.mpf(382885259) / mp.mpf(10) ** 9
th = mp.mpf(5302282237) / mp.mpf(5 * 10 ** 10)
lam = 1 / (2 * (1 - c42))


def h(x):
    x = mp.mpf(x)
    if x <= 0 or x >= 1:
        return mp.mpf(0)
    return -(x * mp.log(x, 2) + (1 - x) * mp.log(1 - x, 2))


def F(x, y):
    x = mp.mpf(x); y = mp.mpf(y)
    K2 = h(x + y - x * y) - (1 - y) * h(x) - (1 - x) * h(y)
    r = th * max(x, y) + (1 - th) * (x + y - x * y)
    return lam * K2 + (1 - lam) * h(r)


# --- coarse float scan (vectorised) --------------------------------------------------------
def hn(x):
    out = np.zeros_like(x); m = (x > 0) & (x < 1); xm = x[m]
    out[m] = -(xm * np.log2(xm) + (1 - xm) * np.log2(1 - xm)); return out

lamf, thf = float(lam), float(th)
u = np.concatenate([np.linspace(0, 1, 3001), np.logspace(-9, -2, 150), 1 - np.logspace(-9, -2, 150)])
u = np.unique(np.clip(u, 0, 1))
X, Y = np.meshgrid(u, u, indexing="ij")
K2 = hn(X + Y - X * Y) - (1 - Y) * hn(X) - (1 - X) * hn(Y)
Fv = lamf * K2 + (1 - lamf) * hn(thf * np.maximum(X, Y) + (1 - thf) * (X + Y - X * Y))
i = np.unravel_index(np.argmin(np.where((X > 1e-4) & (Y > 1e-4) & (X < 1 - 1e-4) & (Y < 1 - 1e-4), Fv, np.inf)), Fv.shape)
print(f"float scan: min F42 over interior = {Fv[(X>1e-4)&(Y>1e-4)&(X<1-1e-4)&(Y<1-1e-4)].min():+.3e} at ({u[i[0]]:.5f},{u[i[1]]:.5f})")
print(f"float scan: #points with F42 < -1e-12 over whole square: {(Fv < -1e-12).sum()}")

# --- high-precision local refinement around the minimiser ----------------------------------
x0, y0 = float(u[i[0]]), float(u[i[1]])
best = (None, None, mp.mpf(10))
for dx in np.linspace(-0.01, 0.01, 41):
    for dy in np.linspace(-0.01, 0.01, 41):
        x = min(max(x0 + dx, 1e-4), 1 - 1e-4); y = min(max(y0 + dy, 1e-4), 1 - 1e-4)
        v = F(x, y)
        if v < best[2]:
            best = (x, y, v)
print(f"mpmath local scan (41x41, +-0.01): min F42 = {mp.nstr(best[2], 8)} at ({best[0]:.5f},{best[1]:.5f})")
print("diagonal minimum (mp) over x in [0.05,0.95]:",
      mp.nstr(min(F(t, t) for t in np.linspace(0.05, 0.95, 181)), 8))
