import math, numpy as np
from scipy.stats import multivariate_normal, norm

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

# EXACT ANALYTIC GAUSSIAN LIMIT (dr -> 0, D -> inf) of the prefix decoupling!!
# Wait: check! When r0, r1 -> r with dr = r1 - r0 -> 0 and D = T / dr^2 (T -> inf):
# Let's verify first by exact Gaussian formula vs MC!
# Wait: as dr -> 0, L_A(t) and L_B(t) are coupled diffusions!
# Even simpler: run fast vectorized MC for r in [0.02, 0.10, 0.25, 0.38] and gamma in [0.3, 0.5, 0.7, 0.85, 0.95]
# on Moffat's exact point (q = 1 - 1/sqrt(2), lam = 1 - h(q), p = 0.38309930)!

q = 1.0 - 1.0 / math.sqrt(2.0)
lam = 1.0 - h_bin(q)

def sim_prefix(r0, r1, D, gamma, base="z_clamp", n_mc=40000):
    rng = np.random.default_rng(123)
    logit_lam = math.log(lam / (1.0 - lam))
    d1 = math.log(r1 / r0)
    d0 = math.log((1.0 - r1) / (1.0 - r0))
    LA = np.zeros(n_mc, dtype=np.float64)
    LB = np.zeros(n_mc, dtype=np.float64)
    for k in range(D):
        pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
        pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
        x = r0 + pA * (r1 - r0)
        y = r0 + pB * (r1 - r0)
        z_lo = np.maximum(x, y)
        z_ind = x + y - x * y
        if base == "z_clamp":
            z_star = np.minimum(z_ind, np.maximum(0.5, z_lo))
        elif base == "max_h":
            z_star = np.clip(0.5, z_lo, np.minimum(x + y, 1.0))
        z = (1.0 - gamma) * z_lo + gamma * z_star
        p00 = 1.0 - z
        p01 = z - x
        p10 = z - y
        u = rng.random(n_mc)
        c0 = u < p00
        c1 = (~c0) & (u < p00 + p01)
        c2 = (~c0) & (~c1) & (u < p00 + p01 + p10)
        c3 = (~c0) & (~c1) & (~c2)
        LA += np.where(c2 | c3, d1, d0)
        LB += np.where(c1 | c3, d1, d0)
    pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
    pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
    a00 = np.mean((1.0 - pA) * (1.0 - pB))
    z_qq = (1.0 - gamma) * q + gamma * 0.5
    H_fg = a00 * h_bin(z_qq)
    H_A = (1.0 - lam) * h_bin(q)
    return a00, (H_fg - H_A) / H_A

print(f"Moffat point: p = {lam + (1-lam)*q:.8f}, ind a00 = {(1-lam)**2:.5f}")
for gamma in [0.5, 0.7, 0.85, 0.95]:
    print(f"\n=== F_gamma (base=z_clamp, gamma={gamma}) on Moffat point ===", flush=True)
    for r, dr, D in [(0.05, 0.02, 1200), (0.15, 0.04, 1000), (0.29, 0.05, 1000), (0.38, 0.05, 1500)]:
        a00, ng = sim_prefix(r - 0.5*dr, r + 0.5*dr, D, gamma, "z_clamp", n_mc=25000)
        print(f"  r={r:.2f}: a00={a00:.5f}, (H_fg - H_A)/H_A = {ng:+.6f}", flush=True)
