import numpy as np
import math
from numba import njit
from scipy.optimize import minimize

def h(x):
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)

# ==============================================================================
# PART 1: EXACT ASYMPTOTIC (n -> inf) analysis of multi-Bernoulli mixtures!
# ==============================================================================
# Consider mu = sum_{r=1}^K w_r * Bern(q_r)^n (with 0 <= q_1 < q_2 < ... < q_K <= 1).
# As n -> inf:
#   - Average coordinate frequency: p = sum_r w_r q_r.
#   - Normalized entropy per coordinate: H(mu) / n -> sum_r w_r h(q_r).
#   - Now sample S ~ Bern(lam)^n:
#     * If lam = 0 (independent A, B):
#       A ~ Bern(q_r)^n (prob w_r), B ~ Bern(q_s)^n (prob w_s).
#       A U B ~ Bern(q_r + q_s - q_r*q_s)^n!
#       Since all distinct (q_r + q_s - q_r*q_s) concentrate on disjoint Hamming spheres as n -> inf,
#       H(A U B_0) / n -> sum_{r, s} w_r w_s * h(q_r + q_s - q_r*q_s)!!
#     * If lam > 0 (FIXED lam in (0, 1)):
#       For A ~ Bern(q_r)^n, on S (size lam*n -> inf), A_S has Hamming weight ~ lam*n*q_r!
#       Since q_1 < q_2 < ... < q_K are STRICTLY DISTINCT, the Hamming weight of A_S UNIQUELY IDENTIFIES
#       component r with probability 1 - exp(-Omega(n))!!
#       Therefore, conditioned on B_S = A_S, B comes from the SAME component r with probability 1 - o(1)!!
#       And within component r, A_{S^c} and B_{S^c} are i.i.d. Bern(q_r), while A_S = B_S!
#       So A U B_lam (within component r) has marginal Bern(q_r + (1-lam)*q_r*(1-q_r))^n!!
#       Wait: let q_r(lam) := q_r + (1 - lam) * q_r * (1 - q_r) = lam*q_r + (1-lam)*(2*q_r - q_r^2)!
#       Is H(A U B_lam | comp=r) / n equal to h(q_r(lam))?
#       WAIT! CHECK! Given S, on S it is Bern(q_r) and on S^c it is Bern(2*q_r - q_r^2).
#       Because S is UNKNOWN (marginalized out!), the marginal distribution of A U B_lam within comp r is
#       EXACTLY i.i.d. Bern(q_r(lam))^n!! (Since each coordinate i is independently in S with prob lam!)
#       YES!! Because S ~ Bern(lam)^n independently across coordinates, conditioned on comp=r,
#       coordinates i=1..n of A U B_lam are 100% INDEPENDENT Bern(q_r(lam))!!
#       THEREFORE, for EVERY fixed lam in (0, 1):
#         H(A U B_lam) / n -> sum_{r=1}^K w_r * h(q_r + (1 - lam) * q_r * (1 - q_r))!!
#
# WAIT A SECOND!! CHECK THAT FORMULA!!
# For a Bernoulli mixture mu = sum_r w_r Bern(q_r)^n:
#   - At lam = 0:      dH_0 / n = sum_{r,s} w_r w_s h(q_r + q_s - q_r*q_s) - sum_r w_r h(q_r).
#   - At lam in (0,1): dH_lam / n = sum_r w_r [ h(q_r + (1-lam)*q_r*(1-q_r)) - h(q_r) ].
#   - Derivative as lam -> 1^- (epsilon = 1 - lam -> 0^+):
#       dH / (n * eps) -> sum_r w_r * q_r * (1 - q_r) * h'(q_r) = sum_r w_r * q_r * (1 - q_r) * log2((1 - q_r) / q_r)!!
#
# HOLD EVERYTHING!! CAN WE MAKE BOTH dH_0 <= 0 AND dH_lam <= 0 FOR ALL lam in (0, 1) AT p < 0.40?!
# Let's optimize over K=5 Bernoulli components right now!

def eval_bern_mixture(ws, qs):
    H0 = sum(w * h(q) for w, q in zip(ws, qs))
    if H0 < 1e-12:
        return 1.0, 0.0
    # lam = 0
    H_lam0 = 0.0
    K = len(ws)
    for r in range(K):
        for s in range(K):
            qu = qs[r] + qs[s] - qs[r] * qs[s]
            H_lam0 += ws[r] * ws[s] * h(qu)
    best = (H_lam0 - H0) / H0
    best_lam = 0.0
    # Check lam in (0, 1) including very close to 1
    for eps in [1e-4, 1e-3, 0.005, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 0.99]:
        H_l = sum(w * h(q + eps * q * (1.0 - q)) for w, q in zip(ws, qs))
        g = (H_l - H0) / H0
        if g > best:
            best = g
            best_lam = 1.0 - eps
    # Also check exact derivative at eps -> 0^+!
    deriv = sum(w * q * (1.0 - q) * math.log2((1.0 - q) / q) for w, q in zip(ws, qs) if 1e-12 < q < 1.0 - 1e-12)
    if deriv > 0:
        # positive for tiny eps!
        best = max(best, 1e-7 * deriv / H0)
    return best, best_lam

print("=== PART 1: Asymptotic K-component Bernoulli Mixtures (n -> inf) ===")
np.random.seed(42)
K = 5
for p_target in [0.35, 0.38, 0.3832, 0.39, 0.395, 0.40, 0.41, 0.42, 0.45]:
    best_val = 1e9
    best_sol = None
    for restart in range(60):
        # z[:K] -> softmax weights, z[K:] -> sigmoid qs (allow 0 and 1 via clamping or wide range)
        x0 = np.random.randn(2 * K) * 2.5
        def parse(z):
            ex = np.exp(z[:K] - np.max(z[:K]))
            ws = ex / np.sum(ex)
            qs = 1.0 / (1.0 + np.exp(-np.clip(z[K:], -25, 25)))
            qs = np.where(qs < 1e-6, 0.0, np.where(qs > 1 - 1e-6, 1.0, qs))
            return ws, qs
        def obj(z):
            ws, qs = parse(z)
            p = float(np.sum(ws * qs))
            H0 = sum(w * h(q) for w, q in zip(ws, qs))
            pen = 0.0
            if p > p_target:
                pen += 200.0 * (p - p_target) ** 2 + 10.0 * (p - p_target)
            if H0 < 0.02:
                pen += 20.0 * (0.02 - H0)
            val, _ = eval_bern_mixture(ws, qs)
            return val + pen
        res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 600})
        ws, qs = parse(res.x)
        p = float(np.sum(ws * qs))
        H0 = sum(w * h(q) for w, q in zip(ws, qs))
        if p <= p_target + 1e-4 and H0 >= 0.01:
            val, bl = eval_bern_mixture(ws, qs)
            if val < best_val:
                best_val = val
                best_sol = (val, bl, p, H0, ws, qs)
    if best_sol is not None:
        val, bl, p, H0, ws, qs = best_sol
        flag = " *** <= 0 BROKEN!! ***" if val <= 1e-9 else ""
        # sort by qs
        ord_i = np.argsort(qs)
        ws_s = [round(float(ws[i]), 4) for i in ord_i if ws[i] > 1e-4]
        qs_s = [round(float(qs[i]), 4) for i in ord_i if ws[i] > 1e-4]
        print(f"  p<={p_target:.4f}: min max_lam (dH/H) = {val:+.6f} (lam={bl:.4f}, p={p:.5f}, H={H0:.4f}) ws={ws_s}, qs={qs_s}{flag}")
