import math, numpy as np
import torch

def h_bin(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

print("=== 1. EXACT Gaussian-limit threshold of F_gamma(base=z_clamp) on Moffat-type continuous prefix + tail! ===")
# Let's understand the EXACT Gaussian limit of the prefix!
# In Comp 0 (weight 1-lam): prefix Bern(r0)^D, tail Bern(q)^M
# In Comp 1 (weight lam):   prefix Bern(r1)^D, tail delta_1^M
# Wait: as dr = r1 - r0 -> 0 and D = T / dr^2 -> inf,
# at every prefix bit k, x_k and y_k are BOTH ~ r, so the correlation of (A_k, B_k) is:
#   rho(r, gamma) = (2*r - F_gamma(r, r) - r^2) / (r*(1-r))
#                 = 1 - gamma * (min(2*r - r^2, 0.5) - r) / (r*(1-r)) !
# Note: for r <= 1 - 1/sqrt(2) = 0.2929, min(2r - r^2, 0.5) = 2r - r^2, so:
#   rho(r, gamma) = 1 - gamma   (EXACTLY 1 - gamma, INDEPENDENT of r!!)
# And for r > 0.2929:
#   rho(r, gamma) = 1 - gamma * (0.5 - r) / (r*(1-r)) > 1 - gamma!
# SO THE WORST CASE OVER r IN (0, 0.5) IS r <= 0.2929, WHERE rho = 1 - gamma!!
# Let's verify in the exact SDE / MC limit what a00(lam, rho) is as a function of (lam, rho),
# and find the EXACT threshold p*(gamma) where a00(lam, 1-gamma) * h((1-gamma)*q + gamma*min(2q-q^2, 0.5)) == (1-lam)*h(q)!!

def estimate_a00_gaussian_limit(lam, rho, n_mc=60000, n_steps=400, dt=0.05):
    """
    Exact Brownian SDE for coupled Bayesian filtering with correlation rho!
    Under Comp c in {0, 1}, drift of signal is (c - 0.5)*mu*dt + dW_t.
    Wait: simpler! Just simulate small-dr Bernoulli with r0=0.14, r1=0.16, D=4000?
    Actually, the SDE is 10x faster and exact!
    Let's write the exact SDE for log-likelihood ratios LA, LB:
      Under signal theta_A in {0, 1} with prior P(theta_A=1) = lam:
      dX_A = (theta_A - 0.5)*dt + dW_A,  wait:
      For Bern(r0) vs Bern(r1) with dr = eps, var = r(1-r), SNR per step = eps^2 / (r(1-r)) = dt.
      In the diffusion limit:
        At each step dt, post_A = sigmoid(logit_lam + LA), post_B = sigmoid(logit_lam + LB).
        dLA = (post_A - 0.5)*dt + sqrt(dt)*Z_A  ? Wait: check Itô!
        Under the marginal law (mixing Comp 0 and Comp 1):
        E[dL | F_t] = (post_A - 0.5)*dt  (Wait: under Comp 1, dL = +0.5*dt + sqrt(dt)*N; under Comp 0, dL = -0.5*dt + sqrt(dt)*N!
        So conditional on F_t, dL = (post_A - 0.5)*dt + sqrt(dt)*Z_A! YES!!)
        AND the two standard normals (Z_A, Z_B) have correlation rho!!
    Let's check that SDE against Bernoulli MC first!
    """
    rng = np.random.default_rng(77)
    logit_lam = math.log(lam / (1.0 - lam))
    LA = np.zeros(n_mc, dtype=np.float64)
    LB = np.zeros(n_mc, dtype=np.float64)
    sq_dt = math.sqrt(dt)
    sq_1mrho2 = math.sqrt(max(0.0, 1.0 - rho * rho))
    for _ in range(n_steps):
        pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
        pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
        z1 = rng.standard_normal(n_mc)
        z2 = rng.standard_normal(n_mc)
        ZA = z1
        ZB = rho * z1 + sq_1mrho2 * z2
        LA += (pA - 0.5) * dt + sq_dt * ZA
        LB += (pB - 0.5) * dt + sq_dt * ZB
    pA = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LA, -40, 40)))
    pB = 1.0 / (1.0 + np.exp(-np.clip(logit_lam + LB, -40, 40)))
    return float(np.mean(pA)), float(np.mean((1.0 - pA) * (1.0 - pB)))

# Verify SDE against Bernoulli MC at lam=0.12757, gamma=0.7 (rho=0.3):
q_m = 1.0 - 1.0 / math.sqrt(2.0)
lam_m = 1.0 - h_bin(q_m)
epA, a00_sde = estimate_a00_gaussian_limit(lam_m, 0.3, n_mc=80000, n_steps=500, dt=0.04)
print(f"SDE sanity check (lam={lam_m:.5f}, rho=0.3): E[pA]={epA:.5f}, a00_sde={a00_sde:.5f} (MC at r=0.15 gave 0.77496!)")

# Compute exact threshold p*(gamma) on ALL (q, lam) Moffat-type continuous-prefix distributions!
print("\nScanning gamma in [0.5, 0.95] for worst-case (q, lam) with continuous prefix (rho = 1 - gamma):")
for gamma in [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
    rho = 1.0 - gamma
    # Precompute a00(lam, rho) on a grid of lam in [0.05, 0.25]
    lams = np.linspace(0.06, 0.22, 17)
    a00_grid = np.array([estimate_a00_gaussian_limit(l, rho, n_mc=40000, n_steps=400, dt=0.05)[1] for l in lams])
    # Interpolate a00(lam)
    best_p = 1.0
    best_ql = None
    for q in np.linspace(0.20, 0.42, 221):
        hq = h_bin(q)
        z_qq = (1.0 - gamma) * q + gamma * min(2*q - q*q, 0.5)
        hz = h_bin(z_qq)
        # Need a00(lam) * hz <= (1 - lam) * hq  <=>  a00(lam) / (1 - lam) <= hq / hz
        target_ratio = hq / hz
        # Find smallest lam where a00(lam)/(1-lam) <= target_ratio
        ratios = a00_grid / (1.0 - lams)
        idx = np.where(ratios <= target_ratio)[0]
        if len(idx) > 0:
            i0 = idx[0]
            if i0 == 0:
                lam_c = lams[0]
            else:
                # linear interp between i0-1 and i0
                r_hi, r_lo = ratios[i0-1], ratios[i0]
                t = (r_hi - target_ratio) / (r_hi - r_lo)
                lam_c = lams[i0-1] + t * (lams[i0] - lams[i0-1])
            p_c = lam_c + (1.0 - lam_c) * q
            if p_c < best_p:
                best_p = p_c
                best_ql = (q, lam_c)
    print(f"  gamma={gamma:.2f} (rho={rho:.2f}): min p_crit = {best_p:.6f} at q={best_ql[0]:.4f}, lam={best_ql[1]:.4f}")
