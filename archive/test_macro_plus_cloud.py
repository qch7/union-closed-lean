import numpy as np
import math
from scipy.optimize import minimize

def h(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

def entropy_vec(v):
    H = 0.0
    for x in v:
        if x > 1e-15:
            H -= x * math.log2(x)
    return H

# Exact n -> inf limit of:
#   Macro-distribution P on {0,1}^K (each bit j repeated m times, n = K*m -> inf),
#   PLUS mass c = alpha / log2(n) on Unif(L_{n-1})!
# Wait: as n = K*m -> inf with lambda = t / n (so on each block j of size m,
# |S cap block_j| ~ Poisson(t / K) independently across j=1..K!):
# Let r := 1 - exp(-t / K) = Pr(S cap block_j != empty) in [0, 1]!
# Look at S_macro in {0,1}^K where bit j is 1 iff S cap block_j != empty:
#   S_macro ~ Bern(r)^K!!
# Now check what happens to the c*Unif(L_{n-1}) cloud when S_macro is realized:
#   - For A in L_{n-1}, its unique zero is in a random block j* (uniform 1..K).
#     Its coordinate i* is in S with prob lambda = t/n -> 0!
#     So A_S = 1^S with prob 1 - o(1)!!
#   - Therefore A in L_{n-1} matches EVERY macro-state y in {0,1}^K such that (y & S_macro) == S_macro
#     (i.e. y_j = 1 for all j in S_macro)!
#   - When A in L_{n-1} unions with macro-state y (matching S_macro):
#     y U A = A (stays in L_{n-1}) iff y_{j*} == 0! Otherwise y U A = 1^n!
#   - Conversely, when A is a macro-state y and B in L_{n-1}:
#     B matches y on S iff y_j = 1 for all j in S_macro (i.e. S_macro subset y)!
#     Wait: if y_j = 1 for all j in S_macro, then B in L_{n-1} has prob c / Z(S_macro) where
#     Z(S_macro) = sum_{z : S_macro subset z} P(z)!
#     And y U B = B (stays in L_{n-1}) iff j* not in y, which has prob (K - |y|) / K!
#   - TOTAL weight landing in L_{n-1} (divided by c) for a given S_macro:
#     * From A in L_{n-1}, B = macro y (with S_macro subset y):
#       prob(B = y | B_S = 1^S) = P(y) / Z(S_macro), times prob(y_{j*} = 0) = (K - |y|) / K!
#     * From A = macro y (with S_macro subset y), B in L_{n-1}:
#       prob(A = y) * (c / Z(S_macro)) * ((K - |y|) / K)!
#     * SUM OF BOTH: 2 * sum_{y : S_macro subset y} (P(y) / Z(S_macro)) * ((K - |y|) / K)!!
#     Wait: if Z(S_macro) == 0 (no macro-state has all 1s on S_macro, i.e. P(1^K) == 0?), then A in L_{n-1} pairs with B in L_{n-1} -> 1^n (0 stays in L_{n-1})!
#   - MEANWHILE, for macro-states A, B ~ P:
#     They run the EXACT Q_r coupling on {0,1}^K with r = 1 - exp(-t/K) in [0, 1]!!
#
# OMG!! THAT FORMULA IS 100% EXACT AS m -> inf!!
# Let's check K = 2 and K = 3 right now!

def eval_macro_plus_cloud(P, K, alpha, r_grid):
    M = 1 << K
    H0_macro = entropy_vec(P)
    H0 = H0_macro + alpha
    if H0 < 1e-12:
        return 1.0, 0.0
    pop = [x.bit_count() for x in range(M)]
    best = -1e9
    best_r = 0.0
    for r in r_grid:
        # Compute Q_r on macro P, AND cloud survival factor beta(r)!
        nu = np.zeros(M)
        beta = 0.0
        for S in range(M):
            ks = pop[S]
            pS = (r ** ks) * ((1.0 - r) ** (K - ks))
            if pS <= 1e-15:
                continue
            # Bucket sums for macro Q_r
            Z = {}
            for x in range(M):
                v = x & S
                Z[v] = Z.get(v, 0.0) + P[x]
            for a in range(M):
                pa = P[a]
                if pa <= 1e-15:
                    continue
                v = a & S
                zv = Z[v]
                if zv <= 1e-15:
                    continue
                for b in range(M):
                    if (b & S) == v and P[b] > 1e-15:
                        nu[a | b] += pS * pa * P[b] / zv
            # Cloud survival for this S: bucket v = S (all 1s on S)
            zS = Z.get(S, 0.0)
            if zS > 1e-15:
                # 2 * sum_{y : (y & S) == S} (P[y] / zS) * ((K - pop[y]) / K)
                s_term = 0.0
                for y in range(M):
                    if (y & S) == S and P[y] > 1e-15:
                        s_term += (P[y] / zS) * ((K - pop[y]) / float(K))
                beta += pS * 2.0 * s_term
        # Also note: for FIXED lambda in (0, 1) (not O(1/n)), r = 1, AND cloud survival is lambda (not 0),
        # so at fixed lam -> 1-, dH -> 0 from below (since macro has r=1 -> no change, cloud loses (1-lam)*alpha < 0)!
        H_nu = entropy_vec(nu) + beta * alpha
        g = (H_nu - H0) / H0
        if g > best:
            best = g
            best_r = r
    return best, best_r

r_grid_coarse = np.linspace(0.0, 1.0, 21)
r_grid_fine = np.linspace(0.0, 1.0, 101)

# First sanity check K=1 (should break at EXACTLY p = 0.4000!)
print("=== Sanity check K=1 (3-layer) ===", flush=True)
for p in [0.395, 0.399, 0.400, 0.401]:
    P = np.array([1.0 - p, p])
    best_a = 1e9
    for a in np.linspace(0.0, 0.5, 51):
        v, _ = eval_macro_plus_cloud(P, 1, a, r_grid_fine)
        best_a = min(best_a, v)
    print(f"  K=1, p={p:.3f}: min_alpha max_r (dH/H) = {best_a:+.6f}", flush=True)

print("\n=== Testing K=2 and K=3 Macro-State + L_{n-1} Cloud! ===", flush=True)
np.random.seed(42)
for K in [2, 3]:
    M = 1 << K
    print(f"\n--- K = {K} ---", flush=True)
    for p_target in [0.370, 0.380, 0.3832, 0.390, 0.395, 0.400]:
        best_val = 1e9
        best_sol = None
        for restart in range(25 if K == 2 else 15):
            x0 = np.random.randn(M + 1) * 2.0
            def parse(z):
                ex = np.exp(z[:M] - np.max(z[:M]))
                P = ex / np.sum(ex)
                alpha = math.exp(max(-10.0, min(5.0, z[M])))
                return P, alpha
            def obj(z):
                P, alpha = parse(z)
                mp = max(sum(P[x] for x in range(M) if (x >> b) & 1) for b in range(K))
                H0 = entropy_vec(P) + alpha
                pen = 0.0
                if mp > p_target:
                    pen += 200.0 * (mp - p_target) ** 2 + 10.0 * (mp - p_target)
                if H0 < 0.05:
                    pen += 20.0 * (0.05 - H0)
                v, _ = eval_macro_plus_cloud(P, K, alpha, r_grid_coarse)
                return v + pen
            res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 500 if K == 2 else 300})
            P, alpha = parse(res.x)
            mp = max(sum(P[x] for x in range(M) if (x >> b) & 1) for b in range(K))
            H0 = entropy_vec(P) + alpha
            if mp <= p_target + 1e-4 and H0 >= 0.02:
                v, br = eval_macro_plus_cloud(P, K, alpha, r_grid_fine)
                if v < best_val:
                    best_val = v
                    best_sol = (v, br, mp, alpha, P)
        if best_sol is not None:
            v, br, mp, alpha, P = best_sol
            flag = " *** <= 0 BROKEN!! ***" if v <= 1e-9 else ""
            print(f"  K={K}, p<={p_target:.4f}: min max_r (dH/H) = {v:+.6f} (r={br:.3f}, mp={mp:.4f}, alpha={alpha:.4f}, P={np.round(P,3)}){flag}", flush=True)
