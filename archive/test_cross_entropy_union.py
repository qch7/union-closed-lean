import math, numpy as np
from scipy.optimize import minimize

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

print("=== TEST 1: Cross-Entropy E[-log2 mu(A U B)] - H(mu) on K-Bernoulli Mixtures ===")
# For mu = sum_j w_j Bern(q_j)^n as n -> inf:
#   H(mu) / n -> sum_j w_j h(q_j)
#   When A ~ Bern(q_j)^n and B ~ Bern(q_k)^n, C = A U B ~ Bern(q_{jk})^n where q_{jk} = q_j + q_k - q_j*q_k!
#   What is -(1/n) log2 mu(C) for typical C ~ Bern(q_{jk})^n?!
#   mu(x) = sum_l w_l q_l^{|x|} (1-q_l)^{n-|x|}
#   So -(1/n) log2 mu(C) -> min_l [ -q_{jk} log2(q_l) - (1 - q_{jk}) log2(1 - q_l) ]
#                         = h(q_{jk}) + min_l D_KL(q_{jk} || q_l)!!
#   WHOA!! Look how clean that exact asymptotic formula is!

def cross_ent_bern_mix(w, q):
    # w sums to 1, q in (0, 1)
    K = len(w)
    H_mu = sum(w[j] * h_bin(q[j]) for j in range(K))
    CE = 0.0
    for j in range(K):
        for k in range(K):
            qjk = q[j] + q[k] - q[j]*q[k]
            # min_l [ -qjk log2 q_l - (1-qjk) log2 (1-q_l) ]
            best = 1e9
            for l in range(K):
                ql = min(max(q[l], 1e-15), 1.0 - 1e-15)
                val = -qjk * math.log2(ql) - (1.0 - qjk) * math.log2(1.0 - ql)
                if val < best:
                    best = val
            CE += w[j] * w[k] * best
    return CE - H_mu

for K in [2, 3, 4, 5]:
    # Minimize p = sum w_j q_j subject to CE - H_mu <= 0!
    best_p = 1.0
    best_sol = None
    for p_cap in np.linspace(0.35, 0.50, 31):
        # minimize CE - H_mu subject to sum w_j q_j <= p_cap
        min_diff = 1e9
        best_wq = None
        for trial in range(40):
            z = np.random.randn(2*K)
            def obj(x):
                w = np.exp(x[:K] - np.max(x[:K])); w /= np.sum(w)
                q = 1.0 / (1.0 + np.exp(-x[K:]))
                p_avg = float(np.sum(w * q))
                pen = 50.0 * max(0.0, p_avg - p_cap)**2
                return cross_ent_bern_mix(w, q) + pen
            res = minimize(obj, z, method='Nelder-Mead', options={'maxiter': 800})
            w = np.exp(res.x[:K] - np.max(res.x[:K])); w /= np.sum(w)
            q = 1.0 / (1.0 + np.exp(-res.x[K:]))
            p_avg = float(np.sum(w * q))
            if p_avg <= p_cap + 1e-4:
                d = cross_ent_bern_mix(w, q)
                if d < min_diff:
                    min_diff = d
                    best_wq = (p_avg, w, q)
        if min_diff < -1e-6:
            print(f"  K={K}: NEGATIVE at p={best_wq[0]:.6f}! diff={min_diff:+.6f}, w={np.round(best_wq[1],4)}, q={np.round(best_wq[2],4)}")
            break
    else:
        print(f"  K={K}: ALWAYS >= 0 for ALL p <= 0.50!")

print("\n=== TEST 2: General Distributions mu on {0,1}^n (n=2, 3) ===")
for n in [2, 3]:
    N = 1 << n
    # Bitmasks
    bits = np.array([[(x >> i) & 1 for i in range(n)] for x in range(N)], dtype=np.float64)
    # Precompute union table
    U = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        for b in range(N):
            U[a, b] = a | b

    def eval_mu(mu):
        H = -np.sum(mu * np.log2(np.maximum(mu, 1e-300)))
        # P(A U B = z)
        # fast: matrix product or loop
        P_ab = np.outer(mu, mu)
        P_c = np.bincount(U.ravel(), weights=P_ab.ravel(), minlength=N)
        CE = -np.sum(P_c * np.log2(np.maximum(mu, 1e-300)))
        max_p = np.max(mu @ bits)
        return CE - H, max_p

    for p_cap in [0.35, 0.40, 0.43, 0.45, 0.48, 0.499]:
        min_diff = 1e9
        best_m = None
        for trial in range(40):
            z0 = np.random.randn(N) * 2.0
            def obj(z):
                mu = np.exp(z - np.max(z)); mu /= np.sum(mu)
                d, mp = eval_mu(mu)
                return d + 100.0 * max(0.0, mp - p_cap)**2
            res = minimize(obj, z0, method='BFGS', options={'maxiter': 200})
            mu = np.exp(res.x - np.max(res.x)); mu /= np.sum(mu)
            d, mp = eval_mu(mu)
            if mp <= p_cap + 1e-4 and d < min_diff:
                min_diff = d
                best_m = (mp, mu)
        print(f"  n={n}, p_cap={p_cap:.3f}: min(CE - H) = {min_diff:+.8f} (at max_p={best_m[0]:.5f})")
        if min_diff < -1e-5:
            print(f"    mu = {np.round(best_m[1], 5)}")
