import math, numpy as np
from scipy.optimize import minimize

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

# For a FIXED (k, theta), we want the EXACT unconditional all-n bound:
#   c_k(theta) = sup_{lam >= 0} inf_{nu in P([0,1])} [ E_nu[X] + lam * E_{nu^k}[ h(r_{k,theta}(X_1..X_k)) - h(X_1) ] ]
# Note: by strong duality (convex hull of {(p(nu), F_{k,theta}(nu))}),
#   c_k(theta) = min { sum_m w_m p(nu_m) : sum_m w_m F_{k,theta}(nu_m) <= 0, w_m >= 0, sum w_m = 1 }!
# Wait: first check the 1-POINT distribution nu = delta_q (where F_{k,theta}(delta_q) = h(r_{k,theta}(q,...,q)) - h(q))!
# If nu = delta_q: F_{k,theta}(delta_q) <= 0  <=>  h(r_{k,theta}(q..q)) <= h(q)  <=>  r_{k,theta}(q..q) >= 1 - q!
# Let's compute the 1-point root q_1(k, theta) AND the 2-point {(q, 1-t), (1, t)} min AND general K-point min!

print("=== PART 1: EXACT 1-POINT ROOT q_1(k, theta) AND 2-POINT MIN OF MIX_k(theta) ===", flush=True)
qs = np.linspace(0.01, 0.4999, 20000)

for k in [2, 3, 4, 5]:
    best_th = None; best_2pt = 0.0; best_1pt = 0.0
    print(f"\n--- k = {k} copies ---", flush=True)
    for th in np.linspace(0.0, 0.95, 20):
        # r_{k, th}(q..q) = th * q + (1 - th) * (1 - (1 - q)^k)
        r = th * qs + (1.0 - th) * (1.0 - (1.0 - qs)**k)
        # 1-point root: smallest q in (0, 0.5) where h(r) <= h(q), i.e., r >= 1 - q!
        ok1 = (r >= 1.0 - qs)
        q1 = float(qs[ok1][0]) if ok1.any() else 0.5
        # 2-point {(q, 1-t), (1, t)}:
        # E[h(r)] = (1-t)^k * h(r(q..q)) <= (1-t) * h(q)  <=>  (1-t)^{k-1} <= h(q) / h(r)
        # => 1 - t <= min(1, (h(q) / h(r))^{1/(k-1)})
        # => p = 1 - (1 - t)*(1 - q) >= 1 - (1 - q) * min(1, (h(q) / h(r))^{1/(k-1)})
        ratio = h_np(qs) / np.maximum(h_np(r), 1e-15)
        one_minus_t = np.minimum(1.0, ratio ** (1.0 / (k - 1)))
        p2 = 1.0 - (1.0 - qs) * one_minus_t
        min_p2 = float(np.min(p2))
        bi = int(np.argmin(p2))
        if min_p2 > best_2pt:
            best_2pt = min_p2; best_th = th; best_1pt = q1
        if th in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70]:
            print(f"  th={th:4.2f} | 1-pt q1={q1:.7f} | 2-pt min p={min_p2:.9f} (at q={qs[bi]:.5f}, r={r[bi]:.5f})", flush=True)
    # Fine grid search for best theta for this k!
    ths_fine = np.linspace(0.0, 0.99, 500)
    b_p2 = 0.0; b_th = 0.0; b_q = 0.0; b_q1 = 0.0
    for th in ths_fine:
        r = th * qs + (1.0 - th) * (1.0 - (1.0 - qs)**k)
        ratio = h_np(qs) / np.maximum(h_np(r), 1e-15)
        one_minus_t = np.minimum(1.0, ratio ** (1.0 / (k - 1)))
        p2 = 1.0 - (1.0 - qs) * one_minus_t
        mp = float(np.min(p2))
        if mp > b_p2:
            b_p2 = mp; b_th = th; b_q = float(qs[int(np.argmin(p2))])
            ok1 = (r >= 1.0 - qs)
            b_q1 = float(qs[ok1][0]) if ok1.any() else 0.5
    print(f"  >>> BEST for k={k}: th*={b_th:.5f} | 1-pt={b_q1:.7f} | 2-pt min p = {b_p2:.9f} (at q={b_q:.5f})", flush=True)
