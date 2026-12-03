import numpy as np
import math
from numba import njit
from scipy.optimize import minimize

@njit
def q_lambda_union_numba(mu, n, lam):
    M = 1 << n
    nu = np.zeros(M, dtype=np.float64)
    # Precompute popcounts
    pop = np.zeros(M, dtype=np.int64)
    for x in range(1, M):
        pop[x] = pop[x >> 1] + (x & 1)
    # Bucket sums array (size M)
    Z = np.zeros(M, dtype=np.float64)
    for S in range(M):
        k = pop[S]
        pS = (lam ** k) * ((1.0 - lam) ** (n - k))
        if pS <= 0.0:
            continue
        # Zero out Z for values v that are submasks of S
        # Simpler: iterate x in 0..M-1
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
            # b must satisfy (b & S) == v <=> b = v | sub where sub is submask of (M-1)^S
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
        lam = lams[i]
        nu = q_lambda_union_numba(mu, n, lam)
        g = (entropy_numba(nu) - H0) / H0
        if g > best:
            best = g
            best_l = lam
    return best, best_l

# ALSO: Fast exact O(n^4) formula for SYMMETRIC layer distributions on ANY n up to 50!!
# Wait: given S of size s (WLOG S = {1..s}) and A of weight k:
# Let j = |A cap S| (0 <= j <= min(k, s)). Given j, A has j ones in S and k-j ones in S^c.
# Conditioning on B_S = A_S means B has the SAME j ones in S, and l_2 = |B cap S^c| ones in S^c (0 <= l_2 <= n-s).
# For fixed (s, j), probability of B having weight j + l_2 (so l_2 ones in S^c) is proportional to:
#   comb(n-s, l_2) * mu_elem(j + l_2) = comb(n-s, l_2) * layer_p[j+l_2] / comb(n, j+l_2).
# Given A has k-j ones in S^c and B has l_2 ones in S^c (uniformly independent on S^c of size m = n-s):
# The union A U B has j ones in S, and u ones in S^c where u = |(A cap S^c) U (B cap S^c)|!
# Number of ways for uniform B2 of size l_2 to have |A2 U B2| = u (with |A2| = a2 = k-j) is:
#   comb(a2, a2 + l_2 - u) * comb(m - a2, u - a2) / comb(m, l_2)!
# Total weight of A U B is j + u!!
# AND by symmetry, A U B is UNIFORM within each Hamming weight layer j + u!!
# SO WE ONLY NEED TO TRACK layer_nu[w] FOR w = 0..n!!

@njit
def build_comb_table(n_max):
    C = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    for i in range(n_max + 1):
        C[i, 0] = 1.0
        for j in range(1, i + 1):
            C[i, j] = C[i - 1, j - 1] + C[i - 1, j]
    return C

@njit
def sym_q_lambda_numba(layer_p, n, lam, C):
    """Exact layer distribution of A U B_lam for symmetric mu on {0,1}^n in O(n^4)!"""
    layer_nu = np.zeros(n + 1, dtype=np.float64)
    # mu_elem[k] = layer_p[k] / C[n, k]
    mu_elem = np.zeros(n + 1, dtype=np.float64)
    for k in range(n + 1):
        mu_elem[k] = layer_p[k] / C[n, k]

    # Sum over s = |S| in 0..n
    for s in range(n + 1):
        p_s = C[n, s] * (lam ** s) * ((1.0 - lam) ** (n - s))
        if p_s <= 1e-18:
            continue
        m = n - s # |S^c|
        # Sum over j = |A cap S| in 0..s
        for j in range(s + 1):
            # Weight of bucket (s, j) = sum_{a2=0}^m C[m, a2] * mu_elem[j + a2]
            Z = 0.0
            for a2 in range(m + 1):
                Z += C[m, a2] * mu_elem[j + a2]
            if Z <= 1e-18:
                continue
            # Probability of landing in bucket (s, j) given |S| = s is C[s, j] * Z!
            # Given bucket (s, j), A2 has size a2 with prob C[m, a2]*mu_elem[j+a2]/Z,
            # B2 has size b2 with prob C[m, b2]*mu_elem[j+b2]/Z.
            pref = p_s * C[s, j] / Z
            for a2 in range(m + 1):
                wa = C[m, a2] * mu_elem[j + a2]
                if wa <= 1e-18:
                    continue
                for b2 in range(m + 1):
                    wb = mu_elem[j + b2] # note: C[m, b2] cancels with denominator of hypergeometric!
                    if wb <= 1e-18:
                        continue
                    w_ab = pref * wa * wb
                    # u = |A2 U B2| ranges from max(a2, b2) to min(m, a2 + b2)
                    u_lo = a2 if a2 > b2 else b2
                    u_hi = m if m < a2 + b2 else a2 + b2
                    for u in range(u_lo, u_hi + 1):
                        # C[m, b2] * hypergeom = C[a2, a2 + b2 - u] * C[m - a2, u - a2]
                        ways = C[a2, a2 + b2 - u] * C[m - a2, u - a2]
                        layer_nu[j + u] += w_ab * ways
    return layer_nu

@njit
def sym_entropy_numba(layer_p, n, C):
    H = 0.0
    for k in range(n + 1):
        pk = layer_p[k]
        if pk > 1e-15:
            # pk spread uniformly over C[n, k] elements -> each has prob pk / C[n,k]
            H += pk * math.log2(C[n, k] / pk)
    return H

@njit
def sym_max_gain_numba(layer_p, n, lams, C):
    H0 = sym_entropy_numba(layer_p, n, C)
    if H0 < 1e-12:
        return 1.0, 0.0
    best = -1e9
    best_l = 0.0
    for i in range(len(lams)):
        nu = sym_q_lambda_numba(layer_p, n, lams[i], C)
        g = (sym_entropy_numba(nu, n, C) - H0) / H0
        if g > best:
            best = g
            best_l = lams[i]
    return best, best_l

C = build_comb_table(40)
lams = np.array([0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.82, 0.9, 0.95, 0.98, 0.995])

# Warmup & cross-check sym_q_lambda_numba against exact q_lambda_union_numba on n=4!
lp_test = np.array([0.3, 0.2, 0.1, 0.25, 0.15])
nu_sym = sym_q_lambda_numba(lp_test, 4, 0.6, C)
mu_full = np.zeros(16)
for x in range(16):
    k = x.bit_count()
    mu_full[x] = lp_test[k] / C[4, k]
nu_full = q_lambda_union_numba(mu_full, 4, 0.6)
nu_full_layers = np.zeros(5)
for x in range(16):
    nu_full_layers[x.bit_count()] += nu_full[x]
assert np.allclose(nu_sym, nu_full_layers, atol=1e-12), f"Mismatch: {nu_sym} vs {nu_full_layers}"
print("Cross-check sym vs full exact: PASSED (1e-12)!", flush=True)

# 1. Test explicit 3-layer & 4-layer & Moffat+3-layer adversarial families on n = 10, 20, 30!
print("\n=== 1. Explicit Adversarial Mixtures (Moffat + 3-layer + 4-layer) on n=20, 30 ===", flush=True)
lams_fine = np.linspace(0.0, 0.999, 40)
for n in [10, 20, 30]:
    # Test: (1-a-b-c)*L0 + a*L1 + b*L_{n-1} + c*L_n, AND Moffat+0^n: w0*L0 + w1*Bern(p0) + w2*Ln
    # Optimize over 5 key layers + Bern(p0) mixture!
    np.random.seed(100 + n)
    for p_target in [0.30, 0.35, 0.38, 0.39, 0.40, 0.42, 0.45, 0.49]:
        best_val = 1e9
        best_info = None
        # (a) Optimize 4-component mixture: L0, L1, L_{n-1}, L_n, plus Bin(n, q)
        for restart in range(25):
            # params: 5 logits for [L0, L1, L_{n-1}, L_n, Bin(n, q)] + logit for q
            x0 = np.random.randn(6) * 2.0
            def make_lp(z):
                ex = np.exp(z[:5] - np.max(z[:5]))
                w = ex / np.sum(ex)
                q = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z[5]))))
                lp = np.zeros(n + 1)
                lp[0] += w[0]
                lp[1] += w[1]
                lp[n - 1] += w[2]
                lp[n] += w[3]
                for k in range(n + 1):
                    lp[k] += w[4] * C[n, k] * (q ** k) * ((1.0 - q) ** (n - k))
                return lp, w, q
            def obj(z):
                lp, w, q = make_lp(z)
                p_c = sum(lp[k] * (k / n) for k in range(n + 1))
                H0 = sym_entropy_numba(lp, n, C)
                pen = 0.0
                if p_c > p_target:
                    pen += 100.0 * (p_c - p_target) ** 2 + 5.0 * (p_c - p_target)
                if H0 < 0.05:
                    pen += 10.0 * (0.05 - H0)
                val, _ = sym_max_gain_numba(lp, n, lams, C)
                return val + pen
            res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 250})
            lp, w, q = make_lp(res.x)
            p_c = sum(lp[k] * (k / n) for k in range(n + 1))
            H0 = sym_entropy_numba(lp, n, C)
            if p_c <= p_target + 1e-4 and H0 >= 0.02:
                val, bl = sym_max_gain_numba(lp, n, lams_fine, C)
                if val < best_val:
                    best_val = val
                    best_info = (val, bl, p_c, H0, w, q)
        if best_info is not None:
            val, bl, pc, H0, w, q = best_info
            flag = " *** <= 0 BROKEN! ***" if val <= 1e-9 else ""
            print(f"  n={n:2d}, p<={p_target:.2f}: min max_lam (dH/H) = {val:+.6f} (lam={bl:.3f}, pc={pc:.4f}, H={H0:.3f}, q={q:.3f}, w={np.round(w,3)}){flag}", flush=True)

# 2. Optimize GENERAL (asymmetric!) distributions on n=2, 3, 4!
print("\n=== 2. General (Asymmetric) Distributions on n=2, 3, 4 ===", flush=True)
for n in [2, 3, 4]:
    M = 1 << n
    np.random.seed(200 + n)
    for p_target in [0.35, 0.38, 0.40, 0.45, 0.48]:
        best_val = 1e9
        best_info = None
        for restart in range(20 if n <= 3 else 10):
            x0 = np.random.randn(M) * 2.0
            def obj(z):
                ex = np.exp(z - np.max(z))
                mu = ex / np.sum(ex)
                mp = 0.0
                for b in range(n):
                    pb = 0.0
                    bit = 1 << b
                    for x in range(M):
                        if x & bit:
                            pb += mu[x]
                    if pb > mp:
                        mp = pb
                H0 = entropy_numba(mu)
                pen = 0.0
                if mp > p_target:
                    pen += 100.0 * (mp - p_target) ** 2 + 5.0 * (mp - p_target)
                if H0 < 0.05:
                    pen += 10.0 * (0.05 - H0)
                val, _ = max_gain_numba(mu, n, lams)
                return val + pen
            res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 300 if n <= 3 else 150})
            ex = np.exp(res.x - np.max(res.x))
            mu = ex / np.sum(ex)
            mp = max(sum(mu[x] for x in range(M) if (x >> b) & 1) for b in range(n))
            H0 = entropy_numba(mu)
            if mp <= p_target + 1e-4 and H0 >= 0.02:
                val, bl = max_gain_numba(mu, n, lams_fine)
                if val < best_val:
                    best_val = val
                    best_info = (val, bl, mp, H0, mu)
        if best_info is not None:
            val, bl, mp, H0, mu = best_info
            flag = " *** <= 0 BROKEN! ***" if val <= 1e-9 else ""
            print(f"  n={n}, p<={p_target:.2f}: min max_lam (dH/H) = {val:+.6f} (lam={bl:.3f}, mp={mp:.4f}, H={H0:.3f}){flag}", flush=True)
