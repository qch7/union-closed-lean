import numpy as np
import math

def h(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

# 1. Exact threshold for 3-layer killer: mu = (1-p)*0^n + c*Unif(L_{n-1}) + (p-c)*1^n, c*log2(n) = alpha
# For given p, alpha: max_{s in [0,1]} [h((1-p)(1-p*s)) + (2*s*(1-p) - 1)*alpha - h(p)] <= 0?
print("=== 1. Exact 3-layer threshold for sup_{lam in [0,1]} [H(A U B_lam) - H(A)] <= 0 ===")
ss = np.linspace(0.0, 1.0, 2001)
for p in np.linspace(0.382, 0.405, 24):
    # We want to know if there exists alpha >= 0 such that for ALL s in [0,1]:
    #   h((1-p)(1-p*s)) - h(p) + (2*s*(1-p) - 1)*alpha <= 0
    # Note: for each s, if 2*s*(1-p) - 1 > 0, this gives an UPPER bound on alpha;
    # if 2*s*(1-p) - 1 < 0, this gives a LOWER bound on alpha;
    # if 2*s*(1-p) - 1 == 0 (i.e. s = 1/(2(1-p))), it requires h((1-p)(1-p*s)) - h(p) <= 0!!
    s_zero = 1.0 / (2.0 * (1.0 - p))
    val_at_szero = h((1.0 - p) * (1.0 - p * s_zero)) - h(p)
    lo_alpha = 0.0
    hi_alpha = 1e9
    feasible = (val_at_szero <= 1e-12)
    for s in ss:
        coeff = 2.0 * s * (1.0 - p) - 1.0
        rhs = h(p) - h((1.0 - p) * (1.0 - p * s))
        if coeff > 1e-9:
            hi_alpha = min(hi_alpha, rhs / coeff)
        elif coeff < -1e-9:
            lo_alpha = max(lo_alpha, rhs / coeff)
    feasible = feasible and (lo_alpha <= hi_alpha + 1e-12)
    print(f"  p={p:.4f}: s_zero={s_zero:.4f}, F(s_zero)={val_at_szero:+.6f}, alpha in [{lo_alpha:.5f}, {hi_alpha:.5f}], feasible={feasible}")
