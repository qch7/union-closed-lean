import numpy as np
import math
from numba import njit
from scipy.optimize import minimize

@njit
def q_lambda_union_numba(mu, n, lam):
    M = 1 << n
    nu = np.zeros(M, dtype=np.float64)
    pop = np.zeros(M, dtype=np.int64)
    for x in range(1, M):
        pop[x] = pop[x >> 1] + (x & 1)
    Z = np.zeros(M, dtype=np.float64)
    for S in range(M):
        k = pop[S]
        pS = (lam ** k) * ((1.0 - lam) ** (n - k))
        if pS <= 0.0:
            continue
        for x in range(M):
            Z[x & S] = 0.0
        for x in range(M):
            Z[x & S] += mu[x]
        for a in range(M):
            ma = mu[a]
            if ma <= 1e-15:
                continue
            v = a & S
            zv = Z[v]
            if zv <= 1e-15:
                continue
            coeff = pS * ma / zv
            comp = (M - 1) ^ S
            sub = comp
            while True:
                b = v | sub
                mb = mu[b]
                if mb > 1e-15:
                    nu[a | b] += coeff * mb
                if sub == 0:
                    break
                sub = (sub - 1) & comp
    return nu

@njit
def entropy_numba(p):
    H = 0.0
    for i in range(len(p)):
        x = p[i]
        if x > 1e-15:
            H -= x * math.log2(x)
    return H

@njit
def max_gain_numba(mu, n, lams):
    H0 = entropy_numba(mu)
    if H0 < 1e-12:
        return 1.0, 0.0
    best = -1e9
    best_l = 0.0
    for i in range(len(lams)):
        nu = q_lambda_union_numba(mu, n, lams[i])
        g = (entropy_numba(nu) - H0) / H0
        if g > best:
            best = g
            best_l = lams[i]
    return best, best_l

@njit
def max_p_numba(mu, n):
    M = 1 << n
    mp = 0.0
    for b in range(n):
        pb = 0.0
        bit = 1 << b
        for x in range(M):
            if x & bit:
                pb += mu[x]
        if pb > mp:
            mp = pb
    return mp

lams_coarse = np.array([0.0, 0.15, 0.35, 0.55, 0.75, 0.88, 0.95, 0.99])
lams_fine = np.linspace(0.0, 0.999, 50)

# Warmup
_ = max_gain_numba(np.array([0.5, 0.2, 0.2, 0.1]), 2, lams_coarse)

print("=== Testing GENERAL (asymmetric) distributions on n = 2, 3, 4 ===", flush=True)
for n in [2, 3, 4]:
    M = 1 << n
    np.random.seed(300 + n)
    print(f"\n--- n = {n} (2^n = {M} free probabilities) ---", flush=True)
    for p_target in [0.35, 0.38, 0.39, 0.395, 0.40, 0.42, 0.45]:
        best_val = 1e9
        best_info = None
        n_restarts = 35 if n <= 3 else 18
        max_it = 500 if n <= 3 else 350
        for r in range(n_restarts):
            x0 = np.random.randn(M) * 2.5
            if r < 3:
                # Seed near 3-layer spike+cloud!
                x0 = np.full(M, -10.0)
                x0[0] = 2.0
                x0[M - 1] = 1.5
                for b in range(n):
                    x0[(M - 1) ^ (1 << b)] = -1.0 + np.random.randn()
            def obj(z):
                ex = np.exp(z - np.max(z))
                mu = ex / np.sum(ex)
                mp = max_p_numba(mu, n)
                H0 = entropy_numba(mu)
                pen = 0.0
                if mp > p_target:
                    pen += 200.0 * (mp - p_target) ** 2 + 10.0 * (mp - p_target)
                if H0 < 0.05:
                    pen += 20.0 * (0.05 - H0)
                val, _ = max_gain_numba(mu, n, lams_coarse)
                return val + pen
            res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": max_it})
            ex = np.exp(res.x - np.max(res.x))
            mu = ex / np.sum(ex)
            mp = max_p_numba(mu, n)
            H0 = entropy_numba(mu)
            if mp <= p_target + 1e-4 and H0 >= 0.02:
                val, bl = max_gain_numba(mu, n, lams_fine)
                if val < best_val:
                    best_val = val
                    best_info = (val, bl, mp, H0, mu)
        if best_info is not None:
            val, bl, mp, H0, mu = best_info
            flag = " *** <= 0 BROKEN!! ***" if val <= 1e-9 else ""
            top_supp = [(bin(i)[2:].zfill(n), round(float(mu[i]), 4)) for i in range(M) if mu[i] > 0.005]
            print(f"  p<={p_target:.3f}: min max_lam (dH/H) = {val:+.6f} (lam={bl:.3f}, mp={mp:.4f}, H={H0:.3f}) {top_supp[:6]}{flag}", flush=True)
