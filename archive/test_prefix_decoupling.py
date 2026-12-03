import math, numpy as np

# Exact DP / Monte Carlo simulation of STATELESS F_gamma on:
#   Comp 0 (weight 1-lam): prefix Bern(r0)^D, tail Bern(q)^M
#   Comp 1 (weight lam):   prefix Bern(r1)^D, tail delta_{1^M}
# Test at Moffat's exact point: q = 1 - 1/sqrt(2) = 0.2928932, lam = 1 - h(q) = 0.1275575, p = 0.3830993!

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

q = 1.0 - 1.0 / math.sqrt(2.0)
lam = 1.0 - h_bin(q)
p_moffat = lam + (1.0 - lam) * q
print(f"Moffat point: q={q:.6f}, lam={lam:.6f}, p={p_moffat:.8f}")

def sim_prefix_decoupling(r0, r1, D, gamma, base="max_h", n_mc=50000):
    """
    Exact Monte Carlo of stateless F_gamma on the D prefix bits!
    At step k, given log-likelihood ratio L_A = log(P(A_<k | Comp 1) / P(A_<k | Comp 0)),
    posterior P(Comp 1 | A_<k) = lam / (lam + (1-lam)*exp(-L_A)) = sigmoid(logit(lam) + L_A).
    Then x = r0 + post_A * (r1 - r0)!
    """
    rng = np.random.default_rng(42)
    logit_lam = math.log(lam / (1.0 - lam))
    d1 = math.log(r1 / r0)
    d0 = math.log((1.0 - r1) / (1.0 - r0))

    LA = np.zeros(n_mc, dtype=np.float64)
    LB = np.zeros(n_mc, dtype=np.float64)
    for k in range(D):
        # sigmoid(logit_lam + L)
        pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
        pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
        x = r0 + pA * (r1 - r0)
        y = r0 + pB * (r1 - r0)
        z_lo = np.maximum(x, y)
        if base == "max_h":
            z_star = np.clip(0.5, z_lo, np.minimum(x + y, 1.0))
        elif base == "z_clamp":
            z_ind = x + y - x * y
            z_star = np.minimum(z_ind, np.maximum(0.5, z_lo))
        z = (1.0 - gamma) * z_lo + gamma * z_star
        p00 = 1.0 - z
        p01 = z - x
        p10 = z - y
        # p11 = x + y - z
        u = rng.random(n_mc)
        # sample (A_k, B_k)
        c0 = u < p00
        c1 = (~c0) & (u < p00 + p01)
        c2 = (~c0) & (~c1) & (u < p00 + p01 + p10)
        c3 = (~c0) & (~c1) & (~c2)
        # A_k = 1 on c2 or c3; B_k = 1 on c1 or c3
        A1 = c2 | c3
        B1 = c1 | c3
        LA += np.where(A1, d1, d0)
        LB += np.where(B1, d1, d0)

    # Posterior probs at step D:
    pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
    pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
    # Prob(A in Comp 0, B in Comp 0) = E[(1 - pA)*(1 - pB)] (exact!)
    # Check marginals: E[pA] should be ~ lam!
    alpha_00 = np.mean((1.0 - pA) * (1.0 - pB))
    alpha_12 = np.mean(pA * (1.0 - pB))
    # Tail entropy per bit under F_gamma:
    z_qq = (1.0 - gamma) * q + gamma * 0.5
    H_fg = alpha_00 * h_bin(z_qq)
    H_A = (1.0 - lam) * h_bin(q)
    return np.mean(pA), alpha_00, alpha_12, (H_fg - H_A) / H_A

for gamma in [0.01, 0.1, 0.5, 1.0]:
    print(f"\n=== gamma = {gamma} (base=max_h) on Moffat point (p=0.383099) ===", flush=True)
    for dr, D in [(0.10, 400), (0.05, 1500), (0.02, 5000)]:
        r0 = 0.38 - 0.5 * dr
        r1 = 0.38 + 0.5 * dr
        # Check marginal of prefix bit: (1-lam)*r0 + lam*r1 <= 0.383
        epA, a00, a12, ng = sim_prefix_decoupling(r0, r1, D, gamma, "max_h", n_mc=30000)
        print(f"  r0={r0:.3f}, r1={r1:.3f}, D={D:4d}: E[pA]={epA:.4f}, a00={a00:.4f} (ind={(1-lam)**2:.4f}), a12={a12:.5f} (ind={lam*(1-lam):.5f}), (H_fg-H_A)/H_A = {ng:+.6f}", flush=True)
