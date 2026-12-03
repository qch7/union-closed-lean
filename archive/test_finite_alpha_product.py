import numpy as np
import math

def h(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

# Check product: N copies of Bern(p)  X  K copies of 3-layer(p, alpha, m -> inf)
# Set r = K / N > 0, and alpha > 0.
# Normalized by N, the entropy gain Delta(lambda) / N is:
# 1. For lambda = t / m (s = exp(-t) in [0, 1]):
#    Block 1 sees lambda -> 0: gives  h(2p - p^2) - h(p)  (< 0 for p > 0.381966)
#    Block 2 sees s in [0, 1]: gives  r * [ h((1-p)(1 - p*s)) - h(p) + (2*s*(1-p) - 1)*alpha ]
# 2. For FIXED lambda in (0, 1) (eps = 1 - lambda in (0, 1)):
#    Block 1 sees eps: gives  h(p + eps*p*(1-p)) - h(p)
#    Block 2 sees eps: gives  -r * alpha * eps
#    (Since h(p + eps*c) - h(p) is concave in eps, max over eps in (0,1) is <= 0 iff
#     derivative at eps -> 0+ is <= 0, i.e.,  r * alpha >= p*(1-p)*log2((1-p)/p) !!)
#
# CHECK IF THERE EXIST r > 0 AND alpha > 0 SUCH THAT:
#   (A) r * alpha >= p*(1-p)*log2((1-p)/p)
#   (B) max_{s in [0, 1]} [ (h(2p - p^2) - h(p)) + r*(h((1-p)(1-p*s)) - h(p)) + r*alpha*(2*s*(1-p) - 1) ] <= 0 !!

print("=== Checking finite-alpha two-scale product: Bern(p)^N x (3-layer(p, alpha))^K ===")
ss = np.linspace(0.0, 1.0, 1001)
for p in np.linspace(0.382, 0.402, 21):
    d0 = h(2*p - p*p) - h(p) # negative
    R_min = p * (1.0 - p) * math.log2((1.0 - p) / p)
    # Note: in (B), let R = r * alpha >= R_min.
    # For fixed r > 0 and R >= R_min, LHS of (B) at s=1 is:
    #   d0 + r*d0 + R*(1 - 2p) = (1 + r)*d0 + R*(1 - 2p) <= 0  =>  r >= (R*(1-2p)/(-d0)) - 1 !
    # AND at s = s_zero = 1/(2*(1-p)), the R term vanishes, giving:
    #   d0 + r * (h(1 - 1.5*p) - h(p)) <= 0  =>  r <= (-d0) / (h(1 - 1.5*p) - h(p)) !
    # Let's scan r and R >= R_min to see if BOTH hold for ALL s in [0, 1]!
    found = False
    best_max = 1e9
    best_params = None
    # Optimal R is as small as possible? Wait: for s > s_zero, coeff of R is > 0; for s < s_zero, coeff of R is < 0!
    # Scan grid of r and R >= R_min
    for r in np.logspace(-3, 2, 200):
        # For fixed r, find if there exists R >= R_min such that for all s:
        #   d0 + r*(h((1-p)(1-p*s)) - h(p)) + R*(2*s*(1-p) - 1) <= 0
        lo_R = R_min
        hi_R = 1e9
        ok = True
        for s in ss:
            base = d0 + r * (h((1.0 - p) * (1.0 - p * s)) - h(p))
            coeff = 2.0 * s * (1.0 - p) - 1.0
            if coeff > 1e-9:
                hi_R = min(hi_R, -base / coeff)
            elif coeff < -1e-9:
                lo_R = max(lo_R, -base / coeff)
            else:
                if base > 1e-12:
                    ok = False
                    break
        if ok and lo_R <= hi_R + 1e-12:
            found = True
            best_params = (r, lo_R, lo_R / r)
            break
    print(f"  p={p:.4f}: BROKEN={found}, params(r, R, alpha)={tuple(round(x,5) for x in best_params) if best_params else None}")
