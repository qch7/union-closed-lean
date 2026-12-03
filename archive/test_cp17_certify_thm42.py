import math
import numpy as np
from scipy.optimize import minimize

def h(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    res = -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))
    return np.where((x <= 0.0) | (x >= 1.0), 0.0, res)

# Exact constants from 30-digit mpmath:
x_star = 0.30909226127459224534
th_star = 0.10604564474259471507
rho_star = 0.23422948006640440688
lam_star = 1.0 / (1.0 + rho_star)
c_star = 0.5 * (1.0 - rho_star)

print(f"x*     = {x_star:.16f}")
print(f"theta* = {th_star:.16f}")
print(f"rho*   = {rho_star:.16f}")
print(f"lam*   = {lam_star:.16f}")
print(f"c*     = {c_star:.16f}")

def F_scalar(x, y, th=th_star, lam=lam_star):
    if x <= 0.0 or y <= 0.0 or x >= 1.0 or y >= 1.0:
        return 0.0
    uv = (1.0 - x) * (1.0 - y)
    r = th * max(x, y) + (1.0 - th) * (1.0 - uv)
    K2 = h(1.0 - uv) - (1.0 - y) * h(x) - (1.0 - x) * h(y)
    return lam * K2 + (1.0 - lam) * h(r)

# 1. Exhaustive multi-start optimization to try to make F(x, y) < 0 on (0, 1)^2!
# By symmetry, test x <= y.
print("\n=== Global minimization audit of F(x, y) on 0 < x <= y < 1 ===")
# Coarse 1000x1000 grid first
N = 1000
g = np.linspace(1e-6, 1.0 - 1e-6, N)
X, Y = np.meshgrid(g, g, indexing='ij')
mask = X <= Y
UV = (1.0 - X) * (1.0 - Y)
R = th_star * Y + (1.0 - th_star) * (1.0 - UV)
K2 = h_np(1.0 - UV) - (1.0 - Y) * h_np(X) - (1.0 - X) * h_np(Y)
F_grid = lam_star * K2 + (1.0 - lam_star) * h_np(R)

# Mask out boundary points and find lowest interior values
# Also check ratio -K2 / h(R) everywhere!
ratio = (-K2) / np.maximum(h_np(R), 1e-15)
print(f"1000x1000 grid: min F = {F_grid.min():+.3e}, max ratio = {ratio.max():.15f} (rho* = {rho_star:.15f})")
idx_r = np.unravel_index(np.argmax(ratio), ratio.shape)
print(f"  argmax ratio at (x={g[idx_r[0]]:.8f}, y={g[idx_r[1]]:.8f})")

# Check if ANY point with |x - y| > 0.005 comes close to rho_star
off_diag = np.abs(X - Y) > 0.005
print(f"  max ratio off-diagonal (|x-y|>0.005): {ratio[off_diag].max():.15f}")
idx_o = np.unravel_index(np.argmax(np.where(off_diag, ratio, -1.0)), ratio.shape)
print(f"  off-diag argmax at (x={g[idx_o[0]]:.6f}, y={g[idx_o[1]]:.6f})")

# Continuous Nelder-Mead / Powell from 100 random starts in 0 < x <= y < 1
rng = np.random.default_rng(7)
worst_F = 1e9
worst_xy = None
for i in range(100):
    a0, b0 = sorted(rng.uniform(1e-4, 1.0 - 1e-4, 2))
    if i < 10:
        a0, b0 = x_star + rng.uniform(-0.05, 0.05), x_star + rng.uniform(-0.05, 0.05)
        a0, b0 = sorted([np.clip(a0, 1e-4, 0.9999), np.clip(b0, 1e-4, 0.9999)])
    res = minimize(lambda z: F_scalar(z[0], z[1]) if (0 < z[0] <= z[1] < 1) else 10.0,
                   [a0, b0], method='Nelder-Mead', options={'xatol': 1e-13, 'fatol': 1e-15, 'maxiter': 5000})
    if res.fun < worst_F and 1e-7 < res.x[0] <= res.x[1] < 1.0 - 1e-7:
        worst_F = res.fun
        worst_xy = res.x
print(f"100 continuous starts: worst interior F = {worst_F:+.3e} at (x={worst_xy[0]:.12f}, y={worst_xy[1]:.12f})")

# 2. Check directional derivatives / Hessian of F(x, y) at (x*, x*) for x <= y!
eps = 1e-6
f0 = F_scalar(x_star, x_star)
# Along diagonal: x = y = x* + t
f_dp = F_scalar(x_star + eps, x_star + eps)
f_dm = F_scalar(x_star - eps, x_star - eps)
# Perpendicular into y > x: x = x* - t, y = x* + t (t > 0)
f_perp = F_scalar(x_star - eps, x_star + eps)
f_perp2 = F_scalar(x_star - 2*eps, x_star + 2*eps)
print(f"\n=== Local behavior at (x*, x*) ===")
print(f"  F(x*, x*)                = {f0:+.3e}")
print(f"  dF/dt_diag               = {(f_dp - f_dm)/(2*eps):+.3e}")
print(f"  d2F/dt_diag^2            = {(f_dp - 2*f0 + f_dm)/(eps**2):+.8f}  (strictly > 0!)")
print(f"  dF/dt_perp (into y > x)  = {(f_perp - f0)/eps:+.8f}  (kink slope from max(x,y)!)")
print(f"  d2F/dt_perp^2 (y > x)    = {(f_perp2 - 2*f_perp + f0)/(eps**2):+.8f}")

# 3. WAIT A SECOND! Look at dF/dt_perp at (x*, x*)!
# Since r = th*y + (1-th)*(x+y-xy) at (x*, x*) equals 0.5, h'(0.5) = 0!!
# So the first derivative of h(r) in the perpendicular direction is ZERO!
# And by symmetry of K2(x, y), the first derivative of K2 in the perpendicular direction is ALSO ZERO!
# So F is C^1 across the diagonal at (x*, x*) AND check its second derivative d2F/dt_perp^2!
