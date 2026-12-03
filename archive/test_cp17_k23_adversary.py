import math
import numpy as np
from scipy.optimize import minimize

def h(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def D(x):
    if x <= 0.0 or x >= 1.0: return 0.0
    return x * (1.0 - x) * math.log2((1.0 - x) / x)

# Also allow GENERAL (non-uniform-in-h) uniform subsets of 2-level trees:
# Wait: for a uniform subset of {0,1}^{K+m}, in branch s of size N_s <= 2^m:
#   N_s = 2^{m * h(q_s)} is the MAX entropy for leaf density q_s!
#   In general, a uniform subset in branch s has log2(N_s) <= m * h(q_s) (if leaf bits are correlated, H_s < m*h(q_s)),
#   OR if leaf bits are conditionally i.i.d. Bern(q_s) (exact product on each branch), then log2(N_s) = m * h(q_s) EXACTLY!
# Let's test BOTH:
#   (A) Exact product leaves: log2(w_s) = m * h(q_s) - C
#   (B) Sub-maximal entropy leaves: log2(w_s) = m * H_s - C with 0 <= H_s <= h(q_s) (still 100% uniform, e.g. correlated leaves!)

def eval_K_tree(K, m, qs, active_mask=None):
    S = 1 << K
    if active_mask is None:
        active_mask = [1] * S
    hs = [h(q) for q in qs]
    max_mh = max(m * hs[s] for s in range(S) if active_mask[s])
    unnorm = [active_mask[s] * (2.0 ** (m * hs[s] - max_mh)) for s in range(S)]
    Z = sum(unnorm)
    w = [u / Z for u in unnorm]

    # Marginals of root bits 0..K-1 (bit j is (s >> (K-1-j)) & 1) and leaf
    ps = []
    for j in range(K):
        shift = K - 1 - j
        ps.append(sum(w[s] for s in range(S) if (s >> shift) & 1))
    p_leaf = sum(w[s] * qs[s] for s in range(S))
    p_max = max(max(ps), p_leaf)

    # Precompute prefix weights and conditional probs x_cond(pref, j) for j=0..K-1
    # pref of length j is an int in 0..(2^j - 1), corresponding to states s with (s >> (K-j)) == pref
    w_pref = [{} for _ in range(K + 1)]
    for s in range(S):
        for j in range(K + 1):
            pref = s >> (K - j)
            w_pref[j][pref] = w_pref[j].get(pref, 0.0) + w[s]

    def x_cond(pref, j):
        wt = w_pref[j].get(pref, 0.0)
        if wt <= 1e-15: return 0.0
        w1 = w_pref[j + 1].get((pref << 1) | 1, 0.0)
        return w1 / wt

    # Compute Delta_k for k=0..K-1 and Delta_leaf!
    deltas = []
    for k in range(K):
        dk = 0.0
        for pref, wt in w_pref[k].items():
            if wt <= 1e-15: continue
            xk = x_cond(pref, k)
            if xk <= 1e-12 or xk >= 1.0 - 1e-12: continue
            dk += wt * D(xk)
            dist = {((pref << 1), (pref << 1) | 1): 1.0}
            for i in range(k + 1, K):
                contrib = 0.0
                ndist = {}
                for (a, b), prob in dist.items():
                    xi = x_cond(a, i)
                    yi = x_cond(b, i)
                    contrib += prob * (h(max(xi, yi)) - 0.5 * (h(xi) + h(yi)))
                    p00 = 1.0 - max(xi, yi)
                    p11 = min(xi, yi)
                    p10 = max(0.0, xi - yi)
                    p01 = max(0.0, yi - xi)
                    if p00 > 1e-15: ndist[(a<<1, b<<1)] = ndist.get((a<<1, b<<1), 0.0) + prob * p00
                    if p11 > 1e-15: ndist[((a<<1)|1, (b<<1)|1)] = ndist.get(((a<<1)|1, (b<<1)|1), 0.0) + prob * p11
                    if p10 > 1e-15: ndist[((a<<1)|1, b<<1)] = ndist.get(((a<<1)|1, b<<1), 0.0) + prob * p10
                    if p01 > 1e-15: ndist[(a<<1, (b<<1)|1)] = ndist.get((a<<1, (b<<1)|1), 0.0) + prob * p01
                dk += wt * 2.0 * xk * (1.0 - xk) * contrib
                dist = ndist
            # Now dist is over pairs of leaves (s_a, s_b) in {0..S-1}^2!
            c_leaf = 0.0
            for (sa, sb), prob in dist.items():
                c_leaf += prob * (h(max(qs[sa], qs[sb])) - 0.5 * (hs[sa] + hs[sb]))
            dk += wt * 2.0 * xk * (1.0 - xk) * m * c_leaf
        deltas.append(dk)
    delta_leaf = sum(w[s] * D(qs[s]) for s in range(S))
    deltas.append(delta_leaf)
    return p_max, ps + [p_leaf], deltas

# Aggressive Nelder-Mead attack on K=2 and K=3 uniform trees!
rng = np.random.default_rng(7)
for K in [2, 3]:
    S = 1 << K
    best_pm = 1.0
    best_sol = None
    for trial in range(120):
        z0 = rng.normal(0.0, 1.5, size=S + 1)
        def loss(z):
            m = math.exp(np.clip(z[0], -3.0, 7.0))
            qs = 1.0 / (1.0 + np.exp(-np.clip(z[1:], -8.0, 8.0)))
            pm, ps, ds = eval_K_tree(K, m, qs)
            viol = sum(max(0.0, d)**2 for d in ds)
            return pm + 200.0 * viol + 5.0 * sum(max(0.0, d) for d in ds)
        res = minimize(loss, z0, method='Nelder-Mead', options={'maxiter': 2500, 'xatol': 1e-5, 'fatol': 1e-6})
        m = math.exp(np.clip(res.x[0], -3.0, 7.0))
        qs = 1.0 / (1.0 + np.exp(-np.clip(res.x[1:], -8.0, 8.0)))
        pm, ps, ds = eval_K_tree(K, m, qs)
        if max(ds) <= 1e-6 and pm < best_pm:
            best_pm = pm
            best_sol = (pm, m, qs, ps, ds)
    print(f"\n=== K={K} Uniform Product-Leaf Tree (120 Nelder-Mead attacks) ===")
    if best_sol:
        pm, m, qs, ps, ds = best_sol
        print(f"  MIN p_max = {pm:.8f} | m={m:.2f}")
        print(f"  ps = {[round(x, 5) for x in ps]}")
        print(f"  qs = {[round(x, 4) for x in qs]}")
        print(f"  ds = {[round(x, 6) for x in ds]}")
    else:
        print("  NO FEASIBLE POINT FOUND!")
