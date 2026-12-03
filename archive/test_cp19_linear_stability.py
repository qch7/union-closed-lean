import numpy as np
from scipy.optimize import minimize

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

c42 = 0.382885259
th42 = 0.10604564474
lam42 = 1.0 / (2.0 * (1.0 - c42))

# Test 1: First-order perturbation of Moffat's measure nu_M = (1-r)*d_{x0} + r*d_1
# by moving eps mass from {x0, 1} to z in (0.31, 0.9999), keeping p = p_M fixed!
# Wait: also test moving eps from {0, 1} (for general base nu = w0 d_0 + wa d_{x0} + w1 d_1)!
x0 = 0.29649
p_M = 0.383051357
r_M = (p_M - x0) / (1.0 - x0)  # 0.123042

print("=== TEST 1: EXACT FIRST-ORDER PERTURBATION OF MOFFAT MEASURE AT z IN (0.30, 1.0) ===")
# Base nu_M: w_a = 1 - r_M at x0, w_1 = r_M at 1.0.
# Add eps at z, remove a*eps from x0 and (1-a)*eps from 1.0 so mean stays p_M:
#   z - a*x0 - (1-a)*1 = 0 => a = (1 - z) / (1 - x0)
# Worst J_th42: couples z completely with 1.0 (h(r(z, 1)) = 0), and keeps base coupling on {x0, 1}!
# Wait: on Moffat base {x0, 1}, what is the WORST J_th42? It's J = W0 (independent!), NOT diag!
# Wait: let's compute EXACT d/deps of (lam*E0 + (1-lam)*E_th42) with BOTH J_base = W0 (where z couples to 1!)
# AND check if ANY valid J_eps beats it!
eps = 1e-6
for lam, th, name in [(lam42, th42, "Thm42 (lam=0.8102, th=0.106)"),
                      (0.90, th42, "0.90*E0 + 0.10*Eth42"),
                      (1.00, 0.0, "Pure E0 (indep)")]:
    print(f"\n--- {name} ---")
    min_ratio = 1e9; min_z = 0
    for z in [0.32, 0.35, 0.383, 0.42, 0.50, 0.65, 0.80, 0.95, 0.99, 0.999, 0.9999]:
        a = (1.0 - z) / (1.0 - x0)
        xs = np.array([x0, z, 1.0])
        ws0 = np.array([1.0 - r_M, 0.0, r_M])
        ws1 = np.array([1.0 - r_M - a*eps, eps, r_M - (1.0-a)*eps])
        # Exact E0
        def E0_fn(w):
            H = np.sum(w * h(xs))
            return np.sum(np.outer(w, w) * h(xs[:,None]+xs[None,:]-xs[:,None]*xs[None,:])) - H
        dE0 = (E0_fn(ws1) - E0_fn(ws0)) / eps
        # Worst possible J_th for ws1: couple z 100% with 1.0, and put x0 independent with remaining 1.0!
        # Wait: exact J = (1 - eps_state) * v1 v1^T + eps_state * v2 v2^T?
        # Even simpler (LOWER BOUND on J_th): h(r_th(z, 1)) = 0, so new atom z gets 0 in <h(r_th), J>
        # AND loses h(z) in -H! Wait: also check change in {x0, 1} block!
        # In state 1 (prob 1 - r_1_state): {x0, 1} independent?
        # Compute exact min over 3-atom valid J for ws1 vs ws0!
        X = xs[:, None]; Y = xs[None, :]
        R = h(th * np.maximum(X, Y) + (1.0 - th) * (X + Y - X*Y))
        # For ws0 (2 atoms {x0, 1}), min J is W0 (since R(x0,x0) > 0, R(x0,1)=R(1,1)=0 => minimize J_{00} => J_{00} = w0^2!)
        Eth0 = np.sum(np.outer(ws0, ws0) * R) - np.sum(ws0 * h(xs))
        # For ws1: since R(x0, 1)=R(z, 1)=R(1, 1)=0, to minimize <R, J> we minimize J_{00}, J_{01}, J_{11}!
        # Wait: by PSD J >= w w^T: J_{00} >= w0^2, J_{11} >= w1^2, AND (J_{00}-w0^2)(J_{11}-w1^2) >= (J_{01}-w0 w1)^2!
        # Even if J_{01} = 0 (requires J_{00} - w0^2 >= w0^2 w1^2 / (J_{11} - w1^2)), let's just check J = W0 vs J with J_{01}=0!
        # Actually with J_11 = w1 (diag on z) and J_01 = 0, J_00 = w0^2 + w0^2 w1^2 / (w1 - w1^2) ~ w0^2 + w0^2 * w1!
        # Compare: at J = W0: d<R, J>/deps = 2*w0*R(x0,z) - 2*a*w0*R(x0,x0).
        # At J_{01}=0, J_{11}=eps*u_diag: min over J_{11} in [eps^2, eps] of [ (w0^2 + w0^2 eps^2/(J11-eps^2))*R(x0,x0) + J11*R(z,z) ]!
        # Minimize w0^2 * eps^2 / t * R00 + t * Rzz over t = J11 - eps^2 > 0 => t = w0*eps*sqrt(R00/Rzz) => 2*w0*eps*sqrt(R00*Rzz)!
        w0 = 1.0 - r_M
        dR_W0 = 2.0 * w0 * R[0, 1] - 2.0 * a * w0 * R[0, 0]
        dR_opt_neg = 2.0 * w0 * np.sqrt(R[0, 0] * R[1, 1]) - 2.0 * a * w0 * R[0, 0]
        # Wait: can J_{01} be 0 while J_{12} = eps - J_{11} >= 0? Yes if eps << r_M!
        dR = min(dR_W0, dR_opt_neg)
        dH = float(h(z)) - a * float(h(x0))
        dEth = dR - dH
        dL = lam * dE0 + (1.0 - lam) * dEth
        t0 = 0.31
        denom = max(0.0, z - t0) * float(h(z))
        ratio = dL / denom if denom > 1e-12 else 999.0
        if ratio < min_ratio: min_ratio = ratio; min_z = z
        print(f"  z={z:.4f}: dE0={dE0:+.5f}, dEth={dEth:+.5f}, dL={dL:+.5f}, dL/((z-0.31)h(z))={ratio:+.5f}")
    print(f"  ==> MIN RATIO = {min_ratio:+.6f} at z={min_z}")
