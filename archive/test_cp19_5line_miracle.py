import numpy as np

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def K2(x, y):
    return h(x + y - x*y) - (1.0 - y)*h(x) - (1.0 - x)*h(y)

c42 = 0.382885259
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))

# Dense grid on [0, 1] including points very close to 1
g = np.unique(np.concatenate([
    np.linspace(0.0, 0.99, 500),
    1.0 - np.logspace(-2, -6, 60),
]))
X, Y = np.meshgrid(g, g, indexing='ij')
K2g = K2(X, Y); mxg = np.maximum(X, Y); uxg = X + Y - X*Y
F42 = lam42 * K2g + (1.0 - lam42) * h(th42 * mxg + (1.0 - th42) * uxg)
print(f"min F42 on grid = {np.min(F42):+.3e}")

hx = h(g)
print("\n=== EXACT kappa^2(t0) FOR F_{th42, lam42}(x, y) >= kappa^2 * [(x-t0)_+ h(x)] * [(y-t0)_+ h(y)] ===")
for t0 in [0.2965, 0.30, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38]:
    delta = c42 - t0
    psi = np.maximum(0.0, g - t0) * hx
    mask = psi > 1e-15
    Fm = F42[np.ix_(mask, mask)]
    P = psi[mask][:, None] * psi[mask][None, :]
    ratio = Fm / P
    idx = np.unravel_index(np.argmin(ratio), ratio.shape)
    gm = g[mask]
    k2 = float(ratio[idx])
    eff = k2 * (delta ** 2)  # coefficient of (H_req)^2!!
    print(f"  t0={t0:.4f} (delta={delta:.4f}): kappa^2={k2:.6f} at ({gm[idx[0]]:.4f},{gm[idx[1]]:.4f})  =>  kappa^2 * delta^2 = {eff:.6f}")

# Also test generalized weight w(x) = ((x - t0)_+)^p * h(x)? No, Thm 47 dual is LINEAR in (x - t0)_+ h(x)!
# Wait: what about OTHER (th, lam) pairs? E.g., th = 0.05, 0.15, 0.25, 0.50!
print("\n=== SCANNING OTHER (th, lam) PAIRS FOR MAX kappa^2 * delta^2 (AND ZERO-LOSS c_base) ===")
for th in [0.05, 0.10604564474, 0.15, 0.20, 0.30, 0.50]:
    hr = h(th * mxg + (1.0 - th) * uxg)
    # Find max lam such that lam*K2 + (1-lam)*hr >= 0 everywhere on grid
    # lam*(hr - K2) <= hr => lam <= min_{hr - K2 > 0} hr / (hr - K2)
    diff = hr - K2g
    valid = diff > 1e-14
    lam_max = float(np.min(hr[valid] / diff[valid])) - 1e-7
    c_base = 1.0 - 1.0 / (2.0 * lam_max)
    F = lam_max * K2g + (1.0 - lam_max) * hr
    best_eff = 0.0; best_t0 = 0.0; best_k2 = 0.0
    for t0 in np.linspace(0.28, 0.38, 41):
        delta = c42 - t0
        if delta <= 0: continue
        psi = np.maximum(0.0, g - t0) * hx
        mask = psi > 1e-15
        k2 = float(np.min(F[np.ix_(mask, mask)] / (psi[mask][:, None] * psi[mask][None, :])))
        eff = k2 * delta * delta
        if eff > best_eff:
            best_eff = eff; best_t0 = t0; best_k2 = k2
    print(f"  th={th:.5f}: lam_max={lam_max:.7f}, c_base={c_base:.9f}, best t0={best_t0:.4f}, kappa^2={best_k2:.5f}, eff=k2*d^2={best_eff:.6f}")
