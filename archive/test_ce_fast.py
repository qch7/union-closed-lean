import math, numpy as np
from scipy.optimize import minimize

print("=== TEST 1: (CE - H) / H on K-Bernoulli Mixtures ===", flush=True)
def cross_ent_bern_mix(w, q):
    q = np.clip(q, 1e-12, 1.0 - 1e-12)
    H_mu = float(-np.sum(w * (q * np.log2(q) + (1-q) * np.log2(1-q))))
    if H_mu < 1e-9:
        return 0.0, 0.0
    qjk = q[:, None] + q[None, :] - q[:, None] * q[None, :]
    logq = np.log2(q)
    log1mq = np.log2(1.0 - q)
    vals = -qjk[:, :, None] * logq[None, None, :] - (1.0 - qjk[:, :, None]) * log1mq[None, None, :]
    best = np.min(vals, axis=2)
    CE = float(np.sum((w[:, None] * w[None, :]) * best))
    return (CE - H_mu) / H_mu, CE - H_mu

np.random.seed(42)
for K in [2, 3, 4]:
    for p_cap in [0.30, 0.35, 0.38, 0.40, 0.43, 0.45, 0.48, 0.499]:
        min_rat = 1e9
        best_wq = None
        for trial in range(25):
            z = np.random.randn(2*K) * 1.5
            def obj(x):
                xc = np.clip(x, -12, 12)
                w = np.exp(xc[:K] - np.max(xc[:K])); w /= np.sum(w)
                q = 1.0 / (1.0 + np.exp(-xc[K:]))
                p_avg = float(np.sum(w * q))
                rat, diff = cross_ent_bern_mix(w, q)
                return rat + 200.0 * max(0.0, p_avg - p_cap)**2
            res = minimize(obj, z, method='Powell', options={'maxiter': 300})
            xc = np.clip(res.x, -12, 12)
            w = np.exp(xc[:K] - np.max(xc[:K])); w /= np.sum(w)
            q = 1.0 / (1.0 + np.exp(-xc[K:]))
            p_avg = float(np.sum(w * q))
            if p_avg <= p_cap + 1e-3:
                rat, diff = cross_ent_bern_mix(w, q)
                if rat < min_rat:
                    min_rat = rat
                    best_wq = (p_avg, w, q, diff)
        if best_wq:
            print(f"  K={K}, p_cap={p_cap:.3f}: min (CE-H)/H={min_rat:+.6f} (p={best_wq[0]:.4f}, w={np.round(best_wq[1],3)}, q={np.round(best_wq[2],3)})", flush=True)
            if min_rat < -1e-4:
                break

print("\n=== TEST 2: (CE - H) / H on General Distributions mu on {0,1}^n (n=2, 3, 4) ===", flush=True)
for n in [2, 3, 4]:
    N = 1 << n
    bits = np.array([[(x >> i) & 1 for i in range(n)] for x in range(N)], dtype=np.float64)
    U = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        for b in range(N):
            U[a, b] = a | b
    U_flat = U.ravel()

    def eval_mu(mu):
        logmu = np.log2(np.maximum(mu, 1e-300))
        H = -float(np.sum(mu * logmu))
        if H < 1e-9:
            return 0.0, 0.0
        P_ab = np.outer(mu, mu).ravel()
        P_c = np.bincount(U_flat, weights=P_ab, minlength=N)
        CE = -float(np.sum(P_c * logmu))
        max_p = float(np.max(mu @ bits))
        return (CE - H) / H, max_p

    for p_cap in [0.10, 0.20, 0.30, 0.38, 0.45, 0.499]:
        min_rat = 1e9
        best_m = None
        for trial in range(25):
            z0 = np.random.randn(N) * 2.0
            def obj(z):
                zc = np.clip(z, -20, 20)
                mu = np.exp(zc - np.max(zc)); mu /= np.sum(mu)
                rat, mp = eval_mu(mu)
                return rat + 200.0 * max(0.0, mp - p_cap)**2
            res = minimize(obj, z0, method='L-BFGS-B', options={'maxiter': 150})
            zc = np.clip(res.x, -20, 20)
            mu = np.exp(zc - np.max(zc)); mu /= np.sum(mu)
            rat, mp = eval_mu(mu)
            if mp <= p_cap + 1e-3 and rat < min_rat:
                min_rat = rat
                best_m = (mp, mu)
        if best_m:
            print(f"  n={n}, p_cap={p_cap:.3f}: min (CE-H)/H={min_rat:+.6f} (max_p={best_m[0]:.4f})", flush=True)
            if min_rat < -1e-4:
                print(f"    mu = {np.round(best_m[1], 4)}", flush=True)
                break
