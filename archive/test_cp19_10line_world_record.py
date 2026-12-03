import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def K2(x, y):
    return h(x + y - x*y) - (1.0 - y)*h(x) - (1.0 - x)*h(y)

c42 = 0.382885259

# STEP 1: Compute exact kappa(x0, th, lam) such that:
#   lam * K2(x, y) + (1 - lam) * h(r_th(x, y)) >= kappa * ((x - x0)_+ * h(x)) * ((y - x0)_+ * h(y))
# on ALL of [0, 1]^2!
# Notice: for F >= 0 on ALL of [0, 1]^2, we need lam <= lam_max(th).
# Let's check for a grid of (th, lam, x0) what kappa and what the resulting lower bound on p_max are!

xs = np.linspace(0.0, 1.0, 501)
X, Y = np.meshgrid(xs, xs, indexing='ij')
K2_grid = K2(X, Y)
mx_grid = np.maximum(X, Y)
ux_grid = X + Y - X * Y

def get_lam_max(th):
    hr = h(th * mx_grid + (1.0 - th) * ux_grid)
    # Need lam * K2 + (1 - lam) * hr >= 0  <=>  lam * (hr - K2) <= hr  <=>  lam <= hr / (hr - K2)
    mask = (K2_grid < -1e-12)
    return float(np.min(hr[mask] / (hr[mask] - K2_grid[mask])))

print("=== STEP 1: EXACT kappa(x0, th, lam) ON [0, 1]^2 ===", flush=True)
for th in [0.05, 0.10604564474, 0.15, 0.20, 0.25, 0.35, 0.50]:
    lmax = get_lam_max(th)
    c_base = 1.0 - 1.0 / (2.0 * lmax)
    hr = h(th * mx_grid + (1.0 - th) * ux_grid)
    # Try lam = lmax (zero base loss!) and slightly smaller lam
    for dl in [0.0, 0.002, 0.005, 0.01]:
        lam = lmax - dl
        F = lam * K2_grid + (1.0 - lam) * hr
        if np.min(F) < -1e-12: continue
        best_gain = 0.0; best_x0 = 0.0; best_kap = 0.0
        for x0 in np.linspace(0.28, 0.378, 50):
            mask = (xs > x0 + 1e-4) & (xs < 0.999)
            xm = xs[mask]
            psi = (xm - x0) * h(xm)
            Fm = F[np.ix_(mask, mask)]
            kap = float(np.min(Fm / (psi[:, None] * psi[None, :])))
            # Gain in p when H_bar = 0.50:
            # kappa * (c42 - x0)^2 * (H_bar)^2 vs 2*lam*(p - c_base)*H
            # So delta_p = kappa * (c42 - x0)^2 * 0.25 / (2*lam * 0.77) - (c42 - c_base)
            c_cur = 1.0 - 1.0 / (2.0 * lam)
            gain = kap * (c42 - x0)**2 * 0.25 / (2.0 * lam * 0.77) - (c42 - c_cur)
            if gain > best_gain:
                best_gain = gain; best_x0 = x0; best_kap = kap
        c_cur = 1.0 - 1.0 / (2.0 * lam)
        if dl == 0.0 or best_gain > 0.0001:
            print(f"  th={th:.4f}, lam={lam:.6f} (c_cur={c_cur:.7f}): best x0={best_x0:.4f}, kappa={best_kap:.5f}, est p_bound(Hbar=0.5) = {c42 + best_gain:.8f}", flush=True)
