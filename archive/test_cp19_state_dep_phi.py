import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

# First check the DIAGONAL bound with optimal phi(x) in [0, 1]!
# For each x in (0, 1), r_th(x, x) = th * x + (1 - th) * (2x - x^2) lies in [x, 2x - x^2].
# So max_{th in [0, 1]} h(r_th(x, x)) is:
#   - if 2x - x^2 <= 0.5 (x <= 1 - 1/sqrt(2) = 0.29289322): h(2x - x^2)  [at th = 0, phi = 0]
#   - if x <= 0.5 <= 2x - x^2 (0.29289322 <= x <= 0.5):     1.0          [at th = (2x-x^2-0.5)/(x-x^2)]
#   - if x >= 0.5:                                           h(x)        [at th = 1, phi = 1]
xs = np.linspace(1e-4, 1.0 - 1e-4, 20001)
s_diag = 2*xs - xs*xs
K2_diag = h(s_diag) - 2*(1-xs)*h(xs)
hr_max_diag = np.where(s_diag <= 0.5, h(s_diag), np.where(xs <= 0.5, 1.0, h(xs)))

# Optimize lambda >= 0 for DIAGONAL bound:
#   c_diag(lam) = 0.5 * (1 - lam + min_x (K2_diag + lam * hr_max_diag) / h(x))
best_c_diag = 0.0
best_lam = 0.0
for lam in np.linspace(0.0, 2.0, 4001):
    val = np.min((K2_diag + lam * hr_max_diag) / h(xs))
    c = 0.5 * (1.0 - lam + val)
    if c > best_c_diag:
        best_c_diag = c; best_lam = lam

idx_min = np.argmin((K2_diag + best_lam * hr_max_diag) / h(xs))
print(f"=== STATE-DEPENDENT phi(x) in [0, 1] (100% VALID LOEWNER J_phi >= J_0!) ===")
print(f"  DIAGONAL ceiling with optimal phi(x) in [0,1]: c = {best_c_diag:.9f} at lam={best_lam:.5f}, worst x={xs[idx_min]:.6f}")
print(f"  Compare Moffat single-letter ceiling:            = 0.383099298")
print(f"  Compare Quantavane WORLD RECORD (Nov 2026):      = 0.383175260")

# NOW CHECK THE FULL 2D SQUARE [0, 1]^2 WITH THAT EXACT phi(x)!!
# Wait: phi(x) = sqrt(th*(x)) where th*(x) = 0 for x <= 1-1/sqrt(2), (2x-x^2-0.5)/(x-x^2) for x in [1-1/sqrt(2), 0.5], 1 for x >= 0.5!
def phi_opt(x):
    s = 2*x - x*x
    th = np.where(s <= 0.5, 0.0, np.where(x <= 0.5, (s - 0.5) / np.maximum(x - x*x, 1e-15), 1.0))
    return np.sqrt(np.clip(th, 0.0, 1.0))

xg = np.linspace(0.0, 1.0, 201)
X, Y = np.meshgrid(xg, xg, indexing='ij')
PX = phi_opt(X); PY = phi_opt(Y)
TH = PX * PY
S = X + Y - X * Y
R = TH * np.maximum(X, Y) + (1.0 - TH) * S
K2 = h(S) - (1.0 - Y) * h(X) - (1.0 - X) * h(Y)
Havg = 0.5 * (h(X) + h(Y))
mask = Havg > 1e-12

best_c_2d = 0.0; best_lam_2d = 0.0
for lam in np.linspace(0.0, 1.0, 401):
    ratio = (K2[mask] + lam * h(R[mask])) / Havg[mask]
    c = 0.5 * (1.0 - lam + np.min(ratio))
    if c > best_c_2d:
        best_c_2d = c; best_lam_2d = lam

ratio = np.where(mask, (K2 + best_lam_2d * h(R)) / np.where(mask, Havg, 1.0), 1e9)
mi = np.unravel_index(np.argmin(ratio), ratio.shape)
print(f"  FULL 2D [0,1]^2 with canonical phi_opt(x):     c = {best_c_2d:.9f} at lam={best_lam_2d:.5f}, worst (x,y)=({xg[mi[0]]:.3f},{xg[mi[1]]:.3f})")

# NOW CHECK: WHAT ABOUT *ANTI-COMONOTONIC* ON x < 1-1/sqrt(2) TOO?!
# Wait: for x < 1-1/sqrt(2), r_anti(x, x) = min(1, 2x) > 2x - x^2!
# Wait: for anti-comonotonic, M_anti - indep is NSD (not PSD)!
# Let's FIRST check what MULTIPLE state-dependent phi_m(x) in [0,1] (all PSD, J_{phi_m} >= J_0!) give on 2D [0,1]^2!!
# Wait: also optimize phi(x) freely on [0, 1] (piecewise linear with 20 knots) on 2D [0,1]^2!
knots = np.linspace(0.0, 1.0, 21)
def eval_phi_2d(params):
    lam = np.exp(params[0])
    vals = 1.0 / (1.0 + np.exp(-params[1:]))
    px = np.interp(xg, knots, vals)
    TH = np.outer(px, px)
    R = TH * np.maximum(X, Y) + (1.0 - TH) * S
    ratio = (K2[mask] + lam * h(R[mask])) / Havg[mask]
    return -(0.5 * (1.0 - lam + np.min(ratio)))

# Start near canonical phi_opt
p0_vals = np.clip(phi_opt(knots), 1e-3, 1.0 - 1e-3)
p0 = np.concatenate(([np.log(max(best_lam_2d, 0.05))], np.log(p0_vals / (1.0 - p0_vals))))
res = minimize(eval_phi_2d, p0, method='Powell', options={'maxiter': 200})
print(f"  OPTIMIZED 2D [0,1]^2 phi(x) in [0,1]:          c = {-res.fun:.9f} at lam={np.exp(res.x[0]):.5f}")
vals_opt = 1.0 / (1.0 + np.exp(-res.x[1:]))
print("  phi*(knots[::2]):", np.round(vals_opt[::2], 4))
