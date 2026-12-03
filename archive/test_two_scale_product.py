import numpy as np
import math

def h(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

print("=== 1. Product: Bern(p)^N x (3-layer)^K ===")
for p in np.linspace(0.395, 0.402, 15):
    R_min = p * (1.0 - p) * math.log2((1.0 - p) / p)
    R_max = (h(p) - h(2.0 * p - p * p)) / (1.0 - 2.0 * p)
    print(f"  p={p:.5f}: R_min={R_min:.6f}, R_max={R_max:.6f}, feasible(R_min<=R_max)={R_min <= R_max}")

print("\n=== 2. Product: Moffat-type ((1-q)*1^N + q*Bern(p0)^N) x (3-layer)^K ===")
# In Moffat-type: p = (1-q)*1 + q*p0 = 1 - q*(1 - p0) => q = (1 - p)/(1 - p0) in (0, 1) (needs p0 < p).
# At lam = 0:
#   H(mu1)/N = q * h(p0)
#   H(A U B_0)/N = q^2 * h(2*p0 - p0^2)  (since 1^N absorbs everything!)
#   So delta_1(0) = q * h(p0) - q^2 * h(2*p0 - p0^2)  (this is the LOSS at lam=0! Want > 0!)
# At lam -> 1- (eps = 1 - lam -> 0+):
#   dH_1 / (N * eps) = q * p0 * (1 - p0) * log2((1 - p0)/p0)
# Also for ALL eps in (0, 1):
#   dH_1(eps) / N = q * [h(p0 + eps*p0*(1-p0)) - h(p0)]
#   We need R >= max_{eps in (0, 1)} (dH_1(eps) / (N * eps))!
#   Notice h(p0 + eps*p0*(1-p0)) is CONCAVE in eps, so the max of (h(p0 + eps*c) - h(p0))/eps is AT eps -> 0+!!
#   So R_min = q * p0 * (1 - p0) * log2((1 - p0)/p0) is EXACT!
# And at lam = 0, we need K*alpha*(1 - 2p) <= N * delta_1(0) => R <= delta_1(0) / (1 - 2p)!
# CHECK IF R_min <= R_max FOR ANY p0 < p!!
for p in np.linspace(0.383, 0.402, 20):
    best_gap = -1e9
    best_p0 = 0.0
    for p0 in np.linspace(0.01, p - 1e-4, 400):
        q = (1.0 - p) / (1.0 - p0)
        delta1 = q * h(p0) - q * q * h(2.0 * p0 - p0 * p0)
        R_max = delta1 / (1.0 - 2.0 * p)
        R_min = q * p0 * (1.0 - p0) * math.log2((1.0 - p0) / p0)
        gap = R_max - R_min
        if gap > best_gap:
            best_gap = gap
            best_p0 = p0
    print(f"  p={p:.5f}: best (R_max - R_min) = {best_gap:+.6f} at p0={best_p0:.4f}, BROKEN={best_gap >= 0}")

print("\n=== 3. WAIT: What if 3-layer uses DIFFERENT frequency p2 != p1? No, max_i p_i <= p means BOTH p1 <= p and p2 <= p! ===")
# Check if choosing p2 < p helps (1 - 2*p2 is LARGER, which HURTS R_max! So p2 = p is optimal!).
