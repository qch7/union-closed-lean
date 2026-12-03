import numpy as np
import math
from numba import njit
from scipy.optimize import minimize

@njit
def h_nb(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

@njit
def eval_bern_mix_nb(ws, qs, eps_grid):
    K = len(ws)
    H0 = 0.0
    for i in range(K):
        H0 += ws[i] * h_nb(qs[i])
    if H0 < 1e-12:
        return 1.0, 0.0
    # lam = 0
    H_lam0 = 0.0
    for r in range(K):
        for s in range(K):
            qu = qs[r] + qs[s] - qs[r] * qs[s]
            H_lam0 += ws[r] * ws[s] * h_nb(qu)
    best = (H_lam0 - H0) / H0
    best_lam = 0.0
    for ei in range(len(eps_grid)):
        eps = eps_grid[ei]
        H_l = 0.0
        for r in range(K):
            q = qs[r]
            H_l += ws[r] * h_nb(q + eps * q * (1.0 - q))
        g = (H_l - H0) / H0
        if g > best:
            best = g
            best_lam = 1.0 - eps
    # Exact derivative at eps -> 0+
    deriv = 0.0
    for r in range(K):
        q = qs[r]
        if 1e-12 < q < 1.0 - 1e-12:
            deriv += ws[r] * q * (1.0 - q) * math.log2((1.0 - q) / q)
    if deriv > 0.0:
        g_d = 1e-6 * deriv / H0
        if g_d > best:
            best = g_d
            best_lam = 0.999999
    return best, best_lam

eps_grid = np.array([1e-5, 1e-4, 1e-3, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 0.95, 0.99])

print("=== PART 1: Asymptotic K=5 Bernoulli Mixtures (n -> inf, fast Numba) ===", flush=True)
np.random.seed(42)
K = 5
for p_target in [0.380, 0.382, 0.3832, 0.385, 0.388, 0.390, 0.392, 0.395, 0.400, 0.410]:
    best_val = 1e9
    best_sol = None
    for restart in range(40):
        x0 = np.random.randn(2 * K) * 2.5
        def parse(z):
            ex = np.exp(z[:K] - np.max(z[:K]))
            ws = ex / np.sum(ex)
            qs = 1.0 / (1.0 + np.exp(-np.clip(z[K:], -25.0, 25.0)))
            qs = np.where(qs < 1e-6, 0.0, np.where(qs > 1.0 - 1e-6, 1.0, qs))
            return ws, qs
        def obj(z):
            ws, qs = parse(z)
            p = float(np.sum(ws * qs))
            H0 = sum(ws[i] * h_nb(qs[i]) for i in range(K))
            pen = 0.0
            if p > p_target:
                pen += 200.0 * (p - p_target) ** 2 + 10.0 * (p - p_target)
            if H0 < 0.02:
                pen += 20.0 * (0.02 - H0)
            val, _ = eval_bern_mix_nb(ws, qs, eps_grid)
            return val + pen
        res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 800})
        ws, qs = parse(res.x)
        p = float(np.sum(ws * qs))
        H0 = sum(ws[i] * h_nb(qs[i]) for i in range(K))
        if p <= p_target + 1e-4 and H0 >= 0.01:
            val, bl = eval_bern_mix_nb(ws, qs, eps_grid)
            if val < best_val:
                best_val = val
                best_sol = (val, bl, p, H0, ws, qs)
    if best_sol is not None:
        val, bl, p, H0, ws, qs = best_sol
        flag = " *** <= 0 BROKEN!! ***" if val <= 1e-9 else ""
        ord_i = np.argsort(qs)
        ws_s = [round(float(ws[i]), 4) for i in ord_i if ws[i] > 1e-4]
        qs_s = [round(float(qs[i]), 4) for i in ord_i if ws[i] > 1e-4]
        print(f"  p<={p_target:.4f}: min max_lam (dH/H) = {val:+.6f} (lam={bl:.4f}, p={p:.5f}, H={H0:.4f}) ws={ws_s}, qs={qs_s}{flag}", flush=True)
