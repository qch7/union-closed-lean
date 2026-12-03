import math
import numpy as np
from scipy.optimize import minimize

def D_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return x * (1.0 - x) * np.log2((1.0 - x) / x)

def exact_chain_avgD_over_H(w):
    L1 = len(w)
    pref = np.zeros(L1 + 1)
    pref[1:] = np.cumsum(w)
    W_tot = pref[L1]
    H = math.log2(W_tot)
    dp = np.zeros((L1, L1))
    for length in range(2, L1 + 1):
        for i in range(L1 - length + 1):
            j = i + length - 1
            W_ij = pref[j + 1] - pref[i]
            ms = np.arange(i, j)
            W0 = pref[ms + 1] - pref[i]
            W1 = W_ij - W0
            p1 = W1 / W_ij
            p0 = W0 / W_ij
            vals = D_np(p1) + p0 * dp[i, ms] + p1 * dp[ms + 1, j]
            dp[i, j] = np.mean(vals)
    return dp[0, L1 - 1] / H, dp[0, L1 - 1], H

print("=== 1. Optimizing ExpChain weights w_0 >= ... >= w_L = 1 (exact O(L^3) DP!) ===", flush=True)
for L in [10, 20, 40, 80]:
    best = (-1.0, "")
    ks = np.arange(L + 1)
    for p in np.linspace(0.5, 4.0, 22):
        w2 = ((L + 1.0) / (ks + 1.0)) ** p
        r, d, h = exact_chain_avgD_over_H(w2)
        if r > best[0]:
            best = (r, f"pow p={p:.2f} (H={h:.2f}, D={d:.3f})")
    for alpha in [0.05, 0.1, 0.2, 0.5, 1.0]:
        for logc in [2, 4, 6, 8, 10, 12]:
            w = 1.0 + (2.0 ** logc) * (np.exp(-alpha * ks) - np.exp(-alpha * L))
            r, d, h = exact_chain_avgD_over_H(w)
            if r > best[0]:
                best = (r, f"exp a={alpha}, logc={logc} (H={h:.2f}, D={d:.3f})")
    for logw0 in [2, 4, 6, 8, 10, 12]:
        w = np.ones(L + 1); w[0] = 2.0 ** logw0
        r, d, h = exact_chain_avgD_over_H(w)
        if r > best[0]:
            best = (r, f"1-spike w0=2^{logw0} (H={h:.2f}, D={d:.3f})")
    print(f"  L={L:3d}: best avgD/H = {best[0]:+.6f}  [{best[1]}]", flush=True)

print("\n=== 2. Free Non-Increasing Weight Optimization at L=40 ===", flush=True)
L = 40
idx_knots = np.unique(np.round(np.geomspace(1, L + 1, 9)).astype(int)) - 1
idx_knots[-1] = L
def knots_to_w(u):
    gaps = np.exp(np.clip(u, -8, 4))
    logw_k = np.zeros(len(idx_knots))
    logw_k[:-1] = np.cumsum(gaps[::-1])[::-1]
    logw = np.interp(np.arange(L + 1), idx_knots, logw_k)
    return np.exp(logw)

best_r = -1.0; best_w = None
rng = np.random.default_rng(7)
for trial in range(4):
    u0 = rng.normal(-0.3, 0.8, size=len(idx_knots) - 1)
    res = minimize(lambda u: -exact_chain_avgD_over_H(knots_to_w(u))[0], u0, method='Nelder-Mead', options={'maxfev': 250})
    if -res.fun > best_r:
        best_r = -res.fun; best_w = knots_to_w(res.x)
r, d, h = exact_chain_avgD_over_H(best_w)
print(f"  Free opt L=40: avgD/H = {r:+.6f}  (D={d:.4f}, H={h:.4f}, log2(w0)={math.log2(best_w[0]):.2f})", flush=True)
print("  First 10 log2(w_k):", [round(math.log2(x), 2) for x in best_w[:10]], flush=True)

print("\n=== 3. Scaling Test: w_k = ((L+1)/(k+1))^p for L = 100 .. 10^8 (exact path MC) ===", flush=True)
def fast_chain_mc(L, p, trials=4000, seed=42):
    rng = np.random.default_rng(seed)
    b0 = float(L + 1)
    if abs(p - 1.0) < 1e-9:
        W_tot = b0 * math.log(b0)
    else:
        W_tot = (b0 ** p) * (b0 ** (1.0 - p) - 1.0) / (1.0 - p)
    H = math.log2(W_tot)
    def W(a, b):
        if abs(p - 1.0) < 1e-9: return math.log(b / a)
        return (b ** (1.0 - p) - a ** (1.0 - p)) / (1.0 - p)
    us = rng.random(trials)
    if abs(p - 1.0) < 1e-9: Ks = b0 ** us
    else: Ks = (1.0 + us * (b0 ** (1.0 - p) - 1.0)) ** (1.0 / (1.0 - p))
    tot_D = 0.0
    for K in Ks:
        lo, hi = 1.0, b0
        while hi - lo > 1.0:
            U = rng.uniform(lo, hi)
            w0 = W(lo, U); w1 = W(U, hi)
            p1 = w1 / (w0 + w1)
            if 0.0 < p1 < 1.0:
                tot_D += p1 * (1.0 - p1) * math.log2((1.0 - p1) / p1)
            if K >= U: lo = U
            else: hi = U
    return (tot_D / trials) / H, tot_D / trials, H

for L in [100, 1000, 10000, 100000, 1000000, 100000000]:
    best = (-1.0, 0.0, 0.0, 0.0)
    for p in [0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8]:
        r, d, h = fast_chain_mc(L, p, trials=2500, seed=11)
        if r > best[0]: best = (r, p, d, h)
    print(f"  L={L:9d}: best avgD/H = {best[0]:+.6f} at p={best[1]:.1f} (D={best[2]:.3f}, H={best[3]:.2f})", flush=True)
