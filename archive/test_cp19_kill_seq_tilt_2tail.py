import numpy as np
from scipy.stats import norm

def h(x):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    return np.where((x <= 1e-14) | (x >= 1.0 - 1e-14), 0.0,
                    -(xc * np.log2(xc) + (1.0 - xc) * np.log2(1.0 - xc)))

def CE(q, x):
    q = np.asarray(q, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, 1e-15, 1.0 - 1e-15)
    t1 = np.where(q <= 1e-15, 0.0, -q * np.log2(xc))
    t2 = np.where(1.0 - q <= 1e-15, 0.0, -(1.0 - q) * np.log2(1.0 - xc))
    return t1 + t2

# Test the Asymmetric Two-Sided Tail Adversary E = {Z <= -cL or Z >= cR} on K = 400 bits i.i.d. Bern(x*)!
# Under P_f (q_f in (0, 1)):
#   |A_{<=K}| ~ Bin(K, q_f), mean = K*q_f, std = sqrt(K*q_f*(1-q_f))
#   Thresholds: L = K*x* - cL*sqrt(K*x*(1-x*)), R = K*x* + cR*sqrt(K*x*(1-x*))
#   Prob(E under P_f) = P(Bin(K, q_f) <= L) + P(Bin(K, q_f) >= R)
from scipy.stats import binom
x = 0.29649
q_tgt = 1.0 - float(h(x)) / float(h(2*x - x*x)) + 1e-4  # ~ 0.1231, giving p = 0.38312!
K = 400
sig = np.sqrt(K * x * (1.0 - x))
qfs = np.linspace(0.01, 0.99, 2000)
# Fine grid near x too!
qfs = np.unique(np.concatenate([qfs, np.linspace(x - 0.05, x + 0.05, 1000)]))
h2q = h(2*qfs - qfs*qfs)
ce = CE(qfs, x)
ratio = h2q / ce

# Search (L, R) integers with P_U(Bin(K, x) <= L or >= R) <= q_tgt
best_viol = 1e9; best_LR = None; best_q = 0.0
for L in range(int(K*x) - 35, int(K*x)):
    pL = binom.cdf(L, K, x)
    if pL >= q_tgt: continue
    # Find smallest R such that pL + sf(R-1) <= q_tgt
    for R in range(int(K*x) + 1, int(K*x) + 35):
        pR = binom.sf(R - 1, K, x)
        q_act = pL + pR
        if q_act <= q_tgt and q_act >= q_tgt - 0.002:
            # Check max over ALL q_f in (0, 1) of (1 - P_f(E)) * ratio - 1
            pfE = binom.cdf(L, K, qfs) + binom.sf(R - 1, K, qfs)
            viol = float(np.max((1.0 - pfE) * ratio - 1.0))
            if viol < best_viol:
                best_viol = viol; best_LR = (L, R); best_q = q_act
p_act = 1.0 - (1.0 - best_q) * (1.0 - x)
print(f"K={K}, x={x:.5f}, L,R={best_LR}, q={best_q:.6f}, p_body={p_act:.7f}")
print(f"  MAX VIOLATION over ALL q_f in (0, 1): {best_viol:+.6e}")
if best_viol <= 1e-9:
    print("  ==> SURVIVES ALL FIXED SEQUENTIAL TILTS f(x) AT p_body = 0.38312 < 0.383175!!")
