import math
import numpy as np

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    res = -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, res)

N = 400
g = np.linspace(1e-4, 1.0 - 1e-4, N)
X, Y = np.meshgrid(g, g, indexing='ij')
HX = h_np(X)
HY = h_np(Y)
K2 = h_np(X + Y - X * Y) - (1.0 - Y) * HX - (1.0 - X) * HY
Hsum = HX + HY

def eval_r(r, name):
    hr = h_np(r)
    best_c = 0.0
    best_lam = 0.0
    best_del = 0.0
    best_xy = (0.0, 0.0)
    for lam in np.linspace(0.05, 1.0, 191):
        val = (lam * K2 + (1.0 - lam) * hr) / Hsum
        idx = np.unravel_index(np.argmin(val), val.shape)
        delta = float(val[idx])
        c = 1.0 - (1.0 - 2.0 * delta) / (2.0 * lam)
        if c > best_c:
            best_c = c
            best_lam = lam
            best_del = delta
            best_xy = (float(g[idx[0]]), float(g[idx[1]]))
    print(f"{name:30s}: c = {best_c:.8f}  (lam={best_lam:.4f}, delta={best_del:+.6f}, argmin=({best_xy[0]:.4f}, {best_xy[1]:.4f}))")
    return best_c, best_lam, best_del

# 1. Pure independent (theta=0)
eval_r(X + Y - X * Y, "theta = 0 (Boppana check)")

# 2. Sweep mix(theta)
best_overall = (0.0, 0.0, 0.0, 0.0)
for th in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    r = th * np.maximum(X, Y) + (1.0 - th) * (X + Y - X * Y)
    c, lam, d = eval_r(r, f"mix(theta={th:.2f})")
    if c > best_overall[0]:
        best_overall = (c, th, lam, d)

# 3. Theorem 40 adaptive a_diag(x) (100% conditionally i.i.d.!)
a_diag = np.zeros_like(g)
mask = (g > 1.0 - 1.0/math.sqrt(2.0)) & (g < 0.5)
a_diag[mask] = np.sqrt(np.clip((2*g[mask] - g[mask]**2 - 0.5) / (g[mask] - g[mask]**2), 0.0, 1.0))
a_diag[g >= 0.5] = 1.0
Ax, Ay = np.meshgrid(a_diag, a_diag, indexing='ij')
r_adiag = (X + Y - X * Y) - Ax * Ay * (np.minimum(X, Y) - X * Y)
eval_r(r_adiag, "Thm40 a_diag (cond-iid!)")

# 4. OPT ceiling (r*)
r_opt = np.clip(0.5, np.maximum(X, Y), np.minimum(1.0, X + Y))
eval_r(r_opt, "OPT r* (ceiling)")

# 5. Also test piecewise / smooth a(x) in Theorem 40!
for p_pow in [0.5, 0.8, 1.0, 1.5, 2.0]:
    a = np.clip(a_diag ** p_pow, 0.0, 1.0)
    Ax, Ay = np.meshgrid(a, a, indexing='ij')
    r = (X + Y - X * Y) - Ax * Ay * (np.minimum(X, Y) - X * Y)
    eval_r(r, f"Thm40 a_diag^{p_pow:.1f}")
