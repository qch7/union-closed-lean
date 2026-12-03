import numpy as np
import math
from scipy.optimize import minimize

def binary_entropy(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def compute_Q_lambda_union_dist(mu, n, lam):
    """
    Given probability vector mu of length 2^n, compute exact distribution nu of A U B_lam where:
      A ~ mu, S ~ Bern(lam)^n, B ~ mu(. | B_S = A_S).
    Exact computation by summing over all S in 2^[n] (for n <= 6).
    """
    M = 1 << n
    nu = np.zeros(M, dtype=np.float64)
    # Precompute popcount of masks
    for S in range(M):
        k = S.bit_count()
        pS = (lam ** k) * ((1.0 - lam) ** (n - k))
        if pS == 0.0:
            continue
        # Group elements x in 0..M-1 by x & S
        # Since S is fixed, buckets are indexed by v = x & S
        buckets = {}
        for x in range(M):
            if mu[x] > 1e-15:
                v = x & S
                buckets.setdefault(v, []).append(x)
        for v, xs in buckets.items():
            Z = sum(mu[x] for x in xs)
            if Z <= 1e-15:
                continue
            coeff = pS / Z
            for a in xs:
                ma = mu[a]
                for b in xs:
                    nu[a | b] += coeff * ma * mu[b]
    return nu

def entropy(p):
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))

def max_p_of_mu(mu, n):
    M = 1 << n
    mp = 0.0
    for b in range(n):
        bit = 1 << b
        pb = sum(mu[x] for x in range(M) if x & bit)
        if pb > mp:
            mp = pb
    return mp

# First test n=1! Wait: on n=1, B_lam for S={0} is B=A (no change), for S=0 is independent!
# Wait: on n=1, A U B_lam has p_new = lam*p + (1-lam)*(2p - p^2) = p + (1-lam)*p*(1-p) > p!
# So for n=1, max_{lam in [0,1]} [H(A U B_lam) - H(A)] > 0 iff p < 1/2! EXACTLY 0.5!!
print("=== Sanity check n=1 ===")
for p in [0.38, 0.45, 0.49, 0.50, 0.51]:
    mu = np.array([1.0 - p, p])
    H0 = entropy(mu)
    best_gain = -1e9
    best_lam = 0.0
    for lam in np.linspace(0.0, 0.99, 50):
        nu = compute_Q_lambda_union_dist(mu, 1, lam)
        g = entropy(nu) - H0
        if g > best_gain:
            best_gain = g
            best_lam = lam
    print(f"  n=1, p={p:.2f}: max_lam [H(A U B_lam) - H(A)] = {best_gain:+.6f} at lam={best_lam:.2f}")

# Now test SYMMETRIC distributions on n=2, 3, 4, 5, 6, AND 3-layer / 4-layer / Moffat+3-layer mixtures!
print("\n=== Testing Symmetric Mixtures (n=2, 3, 4, 5) to try to BREAK max_lam [H(A U B_lam) - H(A)] > 0 ===")
def eval_sym_mu(layer_probs, n, lams):
    # layer_probs[k] = total prob on Hamming weight k (uniform within layer k)
    M = 1 << n
    mu = np.zeros(M)
    for x in range(M):
        k = x.bit_count()
        mu[x] = layer_probs[k] / math.comb(n, k)
    H0 = entropy(mu)
    if H0 < 1e-9:
        return 1.0, 0.0, 0.0
    p_coord = sum(layer_probs[k] * (k / n) for k in range(n + 1))
    best_gain = -1e9
    best_lam = 0.0
    for lam in lams:
        nu = compute_Q_lambda_union_dist(mu, n, lam)
        g = entropy(nu) - H0
        if g > best_gain:
            best_gain = g
            best_lam = lam
    return best_gain / H0, p_coord, best_lam

# Optimize symmetric layer distributions on n=2, 3, 4, 5 for target p = 0.35, 0.38, 0.40, 0.42, 0.45, 0.48!
lams_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
np.random.seed(42)

for n in [2, 3, 4, 5]:
    print(f"\n--- n = {n} (symmetric layer distributions) ---")
    for p_target in [0.30, 0.35, 0.38, 0.40, 0.42, 0.45, 0.48]:
        best_val = 1e9
        best_lp = None
        best_l = None
        for restart in range(25 if n <= 4 else 12):
            # Parameterize layer_probs via softmax logits, penalize p_coord > p_target and tiny H0
            x0 = np.random.randn(n + 1) * 2.0
            def obj(z):
                ex = np.exp(z - np.max(z))
                lp = ex / np.sum(ex)
                p_c = sum(lp[k] * (k / n) for k in range(n + 1))
                pen = 0.0
                if p_c > p_target:
                    pen += 50.0 * (p_c - p_target) ** 2 + 2.0 * (p_c - p_target)
                # Ensure non-degenerate entropy (avoid all mass on 0)
                if lp[0] > 0.995:
                    pen += 10.0 * (lp[0] - 0.995)
                val, _, _ = eval_sym_mu(lp, n, lams_grid)
                return val + pen
            res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 300 if n <= 4 else 150})
            ex = np.exp(res.x - np.max(res.x))
            lp = ex / np.sum(ex)
            val, p_c, bl = eval_sym_mu(lp, n, np.linspace(0.0, 0.995, 25))
            if p_c <= p_target + 1e-4 and lp[0] < 0.999 and val < best_val:
                best_val = val
                best_lp = lp
                best_l = bl
        if best_lp is not None:
            print(f"  p<={p_target:.2f}: min max_lam (dH/H) = {best_val:+.6f} (best_lam={best_l:.3f}) lp={np.round(best_lp, 4)}")
            if best_val <= 0.0:
                print(f"    *** BROKEN AT n={n}, p<={p_target:.2f}!! ***")
