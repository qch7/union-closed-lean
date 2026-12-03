import math, numpy as np
import torch

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

print("=== 1. Exact simulation of gamma-causal coupling on (1-lam)*Bern(q)^n + lam*delta_{1^n} ===")
# Note: in this distribution, the posterior probability of delta_{1^n} depends ONLY on whether prefix is all-1s!
# Once a single 0 appears in A_<k, A is 100% known to be in Bern(q)^n, so x_k = q forever!
# While A_<k = 1^k (all 1s of length k):
#   P(A_<k = 1^k) = lam + (1-lam)*q^k
#   Posterior P(delta_1 | A_<k = 1^k) = lam / (lam + (1-lam)*q^k)
#   So x_k = P(A_k = 1 | A_<k = 1^k) = (lam + (1-lam)*q^{k+1}) / (lam + (1-lam)*q^k) !
# Notice:
#   - As soon as x_k >= 0.5, for (A_<k=1^k, B_<k=1^k), z = max(x_k, x_k) = x_k => A_k = B_k => NEVER SPLITS AGAIN!!
#   - While x_k < 0.5, at step k (from state (1^k, 1^k) with prob P_k):
#       x_k = y_k < 0.5.
#       With gamma-coupling: z_k = x_k + gamma * (min(2*x_k, 0.5) - x_k)  (or x_k + gamma*min(x_k, 0.5-x_k))
#       Actually let's use z_k = min(0.5, x_k + gamma * x_k) (so split prob p10 = p01 = z_k - x_k)!
#       - Prob (0, 0): 1 - z_k -> BOTH now in Bern(q) forever!
#       - Prob (1, 0) or (0, 1): each (z_k - x_k). The "0" side is Bern(q) forever; the "1" side has posterior
#           r_k = lam / (lam + (1-lam)*q^{k+1}) of being delta_1, and (1 - r_k) of being Bern(q)!
#         Wait: if the "1" side is in state 1^{k+1} and the "0" side is in Bern(q), then at steps > k:
#           x = x_{j} (increasing to 1) and y = q. Since the "0" side is ALWAYS Bern(q), the "1" side's component
#           is ALREADY determined by whether it eventually hits a 0 (which happens independently of coupling?
#           YES! Because A ~ mu marginally, so conditioned on A_<k+1 = 1^{k+1}, P(A = 1^n) = r_k ALWAYS!!).
#         WAIT A SECOND!! THAT'S EXACT!!
#         Whether A = 1^n depends ONLY on A, and once B has hit a 0 (so B is in Bern(q)),
#         P(A = 1^n | A_<=k = 1^{k+1}, B_k = 0) = P(A = 1^n | A_<=k = 1^{k+1}) = r_k!!
#         BECAUSE THE COUPLING PRESERVES A's MARGINAL CONDITIONED ON A_<=k!!
#       - Prob (1, 1): 2*x_k - z_k -> stays in state (1^{k+1}, 1^{k+1})!

def eval_spike1_exact(q, lam, gamma):
    """
    Returns exact asymptotic (H_lb - H_A) / n for gamma-causal coupling on (1-lam)*Bern(q)^n + lam*delta_1.
    Also returns exact alpha_12 = P(A in Bern(q), B = 1^n) = P(A = 1^n, B in Bern(q)).
    """
    P_both_all1 = 1.0 # prob (A_<k = 1^k, B_<k = 1^k)
    alpha_12 = 0.0    # prob A = 1^n and B in Bern(q) (one-sided; total cross prob is 2*alpha_12)
    for k in range(200):
        denom = lam + (1.0 - lam) * (q ** k)
        numer = lam + (1.0 - lam) * (q ** (k + 1))
        xk = numer / denom
        if xk >= 0.5:
            # No more splitting from (1^k, 1^k) ever!
            # Wait: what if one side is already 1^{k+1} and other side is Bern(q)? Already counted in alpha_12!
            break
        zk = min(0.5, xk + gamma * xk)
        p10 = zk - xk
        p11 = 2 * xk - zk
        # From (1^k, 1^k), with prob p10 we get (A_k=1, B_k=0)
        # Posterior that A = 1^n given A_<=k = 1^{k+1}:
        rk = lam / numer
        alpha_12 += P_both_all1 * p10 * rk
        P_both_all1 *= p11
        if P_both_all1 < 1e-15:
            break
    # Note: total prob A in Bern(q) is (1 - lam).
    # Prob(A in Bern(q), B in Bern(q)) = (1 - lam) - alpha_12.
    alpha_11 = (1.0 - lam) - alpha_12
    # Asymptotic per-bit entropy of H_lb:
    # - On (Bern(q), Bern(q)) (prob alpha_11): x=y=q -> z = min(0.5, q + gamma*q) -> h(z)
    # - On (Bern(q), 1^n) or (1^n, Bern(q)) (prob 2*alpha_12): z = 1 -> h(1) = 0
    # - On (1^n, 1^n): z = 1 -> h(1) = 0
    zq = min(0.5, q + gamma * q) if q < 0.5 else q
    H_lb_per_bit = alpha_11 * h_bin(zq)
    H_A_per_bit = (1.0 - lam) * h_bin(q)
    return (H_lb_per_bit - H_A_per_bit) / H_A_per_bit, alpha_12

# Scan p = (1-lam)*q + lam to find the MINIMUM p where max_{gamma in (0, 1]} gain <= 0!
gammas = np.concatenate([np.logspace(-4, -1, 20), np.linspace(0.12, 1.0, 30)])
for p in np.linspace(0.30, 0.48, 19):
    worst_max_g = 1e9
    worst_ql = None
    for q in np.linspace(0.01, p - 0.001, 100):
        lam = (p - q) / (1.0 - q)
        if lam <= 0 or lam >= 1:
            continue
        max_g = max(eval_spike1_exact(q, lam, g)[0] for g in gammas)
        if max_g < worst_max_g:
            worst_max_g = max_g
            worst_ql = (q, lam)
    # Also check independent coupling gain at worst_ql!
    q, lam = worst_ql
    # Indep: (1-lam)^2 * h(2q-q^2) - (1-lam)*h(q)
    ind_g = ((1-lam)*h_bin(2*q - q*q) - h_bin(q)) / h_bin(q)
    print(f"p={p:.3f}: min_(q,lam) max_gamma [dH_lb/H] = {worst_max_g:+.6f} at (q={q:.3f}, lam={lam:.4f})  [indep_gain={ind_g:+.5f}]")
