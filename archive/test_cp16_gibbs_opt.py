import math, numpy as np
from scipy.optimize import minimize

def h_np(x):
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc))

# First check 2-point distribution {(q, 1-t), (1, t)} AND general K-point for f_alpha(r) = h(r) + alpha * r!
# Wait: remember! For alpha < 0, E_{mu_alpha}[X] <= E_U[X] <= p_max(F) ALWAYS!!
# What about for a SINGLE distribution mu_alpha satisfying:
#   E_{X perp Y}[ h(r(X,Y)) + alpha * r(X,Y) ] <= E[ h(X) + alpha * X ] ?
# Check BOTH r_ind(x,y) = x + y - x*y AND r_opt_alpha(x,y) = clip(2^alpha/(1+2^alpha), max(x,y), min(1, x+y))!
# WAIT A SECOND!! Check whether at alpha < 0, 2-point {(q, 1-t), (1, t)} beats 0.383175!!

print("=== 2-POINT EXACT CHECK OF THEOREM 39 (alpha <= 0) ===", flush=True)
print(f"{'alpha':>8} | {'r_peak':>8} | {'ind2 min p':>14} | {'OPT2 min p':>14} | {'OPT2 q*, t*':>22}")
qs = np.linspace(0.05, 0.499, 2000)
for alpha in [0.0, -0.05, -0.1, -0.2, -0.3, -0.4, -0.5, -0.7, -1.0, -1.5, -2.0]:
    r_pk = (2.0**alpha) / (1.0 + 2.0**alpha)
    # On 2-point {(q, 1-t), (1, t)}:
    # RHS = (1-t)*(h(q) + alpha*q) + t*alpha
    # LHS = (1-t)^2*(h(r(q,q)) + alpha*r(q,q)) + (1 - (1-t)^2)*alpha
    # Note: LHS - RHS = (1-t) * [ (1-t)*(h(r) + alpha*r - alpha) - (h(q) + alpha*q - alpha) ] <= 0
    # Let A(q) = h(q) - alpha*(1 - q)  (NOTE: since alpha <= 0, -alpha*(1-q) >= 0, so A(q) > 0!!)
    # Let B(q) = h(r(q,q)) - alpha*(1 - r(q,q))
    # Constraint: (1 - t) * B(q) <= A(q)  <=>  1 - t <= A(q) / B(q)
    # Objective: p = 1 - (1 - t)*(1 - q) >= 1 - (1 - q) * min(1, A(q) / B(q))!
    A = h_np(qs) - alpha * (1.0 - qs)
    # Ind2
    r_ind = 2.0 * qs - qs * qs
    B_ind = h_np(r_ind) - alpha * (1.0 - r_ind)
    p_ind = 1.0 - (1.0 - qs) * np.minimum(1.0, A / np.maximum(B_ind, 1e-15))
    # OPT2
    r_opt = np.clip(r_pk, qs, np.minimum(1.0, 2.0 * qs))
    B_opt = h_np(r_opt) - alpha * (1.0 - r_opt)
    p_opt = 1.0 - (1.0 - qs) * np.minimum(1.0, A / np.maximum(B_opt, 1e-15))
    bi = int(np.argmin(p_opt))
    print(f"{alpha:+8.3f} | {r_pk:8.5f} | {np.min(p_ind):14.9f} | {np.min(p_opt):14.9f} | q={qs[bi]:.5f}, t={1-A[bi]/B_opt[bi]:.5f}")
