import math
import numpy as np
import torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def eval_Hrho(mu, n, rho):
    """
    Stateless fixed-correlation causal coupling H_rho(x, y):
      a00 = (1-x)(1-y) + rho * min(x,y) * (1 - max(x,y))  [linear interpolation between ind and comonotonic!]
    Wait: let's check both 'linear' (a00 = (1-rho)*(1-x)*(1-y) + rho*(1-max(x,y)))
    and 'pearson' (a00 = (1-x)*(1-y) + rho*sqrt(x*(1-x)*y*(1-y)), clipped).
    Here we use exact linear interpolation between independent (rho=0) and comonotonic (rho=1):
      a00 = (1 - rho)*(1 - x)*(1 - y) + rho*(1 - max(x, y))
    which is ALWAYS valid for all rho in [0, 1] and all x, y in [0, 1]!
    """
    B = mu.shape[0]
    N = 1 << n
    P = torch.ones((B, 1, 1), dtype=torch.float64)
    H_lb = torch.zeros(B, dtype=torch.float64)
    for k in range(n):
        K = 1 << k; rem = N // (2 * K)
        m_k1 = mu.view(B, 2 * K, rem).sum(dim=2).view(B, K, 2)
        m_k = m_k1.sum(dim=2)
        q = m_k1[:, :, 1] / torch.where(m_k > 1e-15, m_k, torch.ones_like(m_k))
        x = q[:, :, None].expand(B, K, K)
        y = q[:, None, :].expand(B, K, K)
        a00 = (1.0 - rho) * (1.0 - x) * (1.0 - y) + rho * (1.0 - torch.maximum(x, y))
        H_lb = H_lb + torch.sum(P * torch.where((a00 < 1e-12) | (a00 > 1 - 1e-12), torch.zeros_like(a00), h_t(1.0 - a00)), dim=(1, 2))
        if k < n - 1:
            a01 = torch.clamp((1.0 - x) - a00, min=0.0)
            a10 = torch.clamp((1.0 - y) - a00, min=0.0)
            a11 = torch.clamp(a00 + x + y - 1.0, min=0.0)
            Pn = torch.empty((B, K, 2, K, 2), dtype=torch.float64)
            Pn[:, :, 0, :, 0] = P * a00
            Pn[:, :, 0, :, 1] = P * a01
            Pn[:, :, 1, :, 0] = P * a10
            Pn[:, :, 1, :, 1] = P * a11
            P = Pn.reshape(B, 2 * K, 2 * K)
    return H_lb

# 1. Exhaustive over ALL uniform subsets of {0,1}^3, and 20,000 random uniform subsets of {0,1}^4 and {0,1}^5!
print("=== TEST 1: Uniform subsets mu = Unif(S) under stateless H_rho (linear ind-como mix) ===", flush=True)
for rho in [0.0, 0.25, 0.50, 0.70, 0.85, 0.95]:
    print(f"\n--- rho = {rho:.2f} ---", flush=True)
    # n = 3 exhaustive (all 247 subsets of size >= 2)
    n = 3; N = 8
    idx_a = torch.arange(N)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    mus = []
    for mask in range(1, 1 << N):
        if bin(mask).count('1') < 2: continue
        v = torch.tensor([(mask >> u) & 1 for u in range(N)], dtype=torch.float64)
        mus.append(v / v.sum())
    mu = torch.stack(mus, dim=0)
    H0 = -torch.sum(mu * torch.log2(torch.clamp(mu, min=1e-15)), dim=1)
    Hlb = eval_Hrho(mu, n, rho)
    max_p = torch.max(torch.matmul(mu, bmat), dim=1).values
    fail = Hlb <= H0 + 1e-9
    min_fail_p = max_p[fail].min().item() if fail.any() else 9.0
    if fail.any():
        bi = torch.where(fail)[0][torch.argmin(max_p[fail])].item()
        supp = [bin(u)[2:].zfill(n) for u in range(N) if mu[bi, u] > 1e-6]
        print(f"  n=3 EXHAUSTIVE: min max_p with Hlb <= H0 is {min_fail_p:.6f}, supp={supp}", flush=True)
    else:
        print(f"  n=3 EXHAUSTIVE: ZERO failures!", flush=True)

    # n = 4: 5000 random subsets biased toward max_p < 0.48
    n = 4; N = 16
    idx_a = torch.arange(N)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    rng = np.random.default_rng(42)
    mus4 = []
    # Also explicitly include Hamming balls / spheres / low-weight subsets!
    for w_max in [1, 2]:
        v = torch.tensor([1.0 if bin(u).count('1') <= w_max else 0.0 for u in range(N)], dtype=torch.float64)
        mus4.append(v / v.sum())
    for _ in range(8000):
        # Sample subsets biased toward low Hamming weight!
        probs = np.array([0.85 if bin(u).count('1') <= 1 else (0.55 if bin(u).count('1') == 2 else 0.15) for u in range(N)])
        sel = rng.random(N) < probs
        if sel.sum() < 2: continue
        v = sel.astype(np.float64) / sel.sum()
        if (v @ bmat.numpy()).max() < 0.50:
            mus4.append(torch.tensor(v, dtype=torch.float64))
        if len(mus4) >= 1500: break
    mu4 = torch.stack(mus4, dim=0)
    H0 = -torch.sum(mu4 * torch.log2(torch.clamp(mu4, min=1e-15)), dim=1)
    Hlb = eval_Hrho(mu4, n, rho)
    max_p = torch.max(torch.matmul(mu4, bmat), dim=1).values
    fail = Hlb <= H0 + 1e-9
    if fail.any():
        bi = torch.where(fail)[0][torch.argmin(max_p[fail])].item()
        supp = [bin(u)[2:].zfill(n) for u in range(N) if mu4[bi, u] > 1e-6]
        print(f"  n=4 ({len(mus4)} low-p subsets): min max_p with Hlb <= H0 is {max_p[bi].item():.6f}, supp={supp}", flush=True)
    else:
        print(f"  n=4 ({len(mus4)} low-p subsets): ZERO failures below 0.50! min (Hlb-H0)/H0 = {((Hlb-H0)/H0).min().item():+.6f}", flush=True)

# 2. CRITICAL LARGE-N TEST: Uniformized Moffat-like / 2-block / 3-layer UNIFORM subsets S subset {0,1}^n!
#    WAIT A SECOND! Can a UNIFORM subset S subset {0,1}^n defeat H_rho for rho -> 1^- (say rho = 0.90)?!
#    Think! Take S = ({0} x S_0 x {0^L}) u ({1} x {1^M} x {0,1}^L) where |S_0| = 2^{M h(q)} and 2^L = (lambda/(1-lambda)) * 2^{M h(q)}!
#    WAIT: What if S_1 = {1^M} x {0,1}^L has L = M h(q) bits?
#    On S, what is H_lb^{(H_rho)} when A is on Branch 0 and B is on Branch 1?!
#      On bits 1..M: (q, 1) -> union is 1 -> 0 bits!
#      On bits M+1..M+L: (0, 1/2) -> union is 1/2 -> L = M h(q) bits!!
#    SO EVEN IF A AND B ARE IN DIFFERENT BRANCHES, WE STILL GET L = M h(q) BITS!!
#    WAIT A SECOND!! WHAT IF WE PUT 1^L ON BRANCH 0'S EXTRA BITS?!
#      Then extra bits have marginal (1 - lambda)*1 + lambda*(1/2) = 1 - lambda/2 > 0.5!! (TOO BIG!)
#    WHAT IF WE PUT Bern(p)^L ON BRANCH 0 AND Bern(p)^L ON BRANCH 1?!
#      Check! Let S_0 = {0} x Bin(M, q) x Bin(L, r), S_1 = {1} x {1^M} x Bin(L, s)!
#      For S_0 and S_1 to have ratio (1-lambda)/lambda, we need:
#        M h(q) + L h(r) = L h(s)  ==>  L (h(s) - h(r)) = M h(q)!!
#      OH!! MY!! GOD!! STOP EVERYTHING!! TEST THAT UNIFORM SUBSET RIGHT NOW!!
print("\n=== TEST 2: Uniformized 2-branch subset S_0 = {0} x Bin(M,q) x Bin(L,r), S_1 = {1} x {1^M} x Bin(L,s) ===", flush=True)
def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def Hrho_bit(x, y, rho):
    a00 = (1.0 - rho)*(1.0 - x)*(1.0 - y) + rho*(1.0 - max(x, y))
    return h_s(1.0 - a00)

# For ANY (q, r, s, lam) with h(s) > h(r) (so L/M = h(q) / (h(s) - h(r)) > 0):
#   Total entropy per M: H0/M = h(q) + (L/M)*h(r) = (L/M)*h(s) = h(q)*h(s)/(h(s) - h(r))!
#   Marginals:
#     p_bit0 = lam
#     p_M = (1 - lam)*q + lam*1
#     p_L = (1 - lam)*r + lam*s
#   Wait: with a continuous prefix (or sign-flipped prefix!) before bit 0, a00_pref = (1-lam)^2 (or a00(lam, rho))!
#   Let's check BOTH a00_pref = (1-lam)^2 (sign-flipped/ind!) AND a00_pref = (1-rho)*(1-lam)^2 + rho*(1-lam)!
for rho in [0.0, 0.25, 0.50, 0.75, 0.90, 0.98]:
    best_p_indpref = 1.0; best_cfg1 = None
    best_p_rhopref = 1.0; best_cfg2 = None
    for q in np.linspace(0.05, 0.45, 25):
        for r in np.linspace(0.0, 0.45, 25):
            for s in np.linspace(0.05, 0.95, 35):
                if h_s(s) <= h_s(r) + 1e-4: continue
                L_over_M = h_s(q) / (h_s(s) - h_s(r))
                H0_M = L_over_M * h_s(s)
                # Tail entropies per M:
                E00 = Hrho_bit(q, q, rho) + L_over_M * Hrho_bit(r, r, rho)
                E01 = 0.0 + L_over_M * Hrho_bit(r, s, rho)
                E11 = 0.0 + L_over_M * Hrho_bit(s, s, rho)
                for lam in np.linspace(0.02, 0.48, 25):
                    mp = max(lam, (1-lam)*q + lam, (1-lam)*r + lam*s)
                    if mp >= max(best_p_indpref, best_p_rhopref): continue
                    # Case 1: ind prefix (e.g. sign-flipped / independent)
                    a00_1 = (1-lam)**2; a01_1 = lam*(1-lam); a11_1 = lam**2
                    Hlb1 = a00_1*E00 + 2*a01_1*E01 + a11_1*E11
                    if Hlb1 <= H0_M and mp < best_p_indpref:
                        best_p_indpref = mp; best_cfg1 = (q, r, s, lam, L_over_M)
                    # Case 2: 1-bit rho prefix
                    a00_2 = (1-rho)*(1-lam)**2 + rho*(1-lam)
                    a01_2 = (1-lam) - a00_2
                    a11_2 = lam - a01_2
                    Hlb2 = a00_2*E00 + 2*a01_2*E01 + a11_2*E11
                    if Hlb2 <= H0_M and mp < best_p_rhopref:
                        best_p_rhopref = mp; best_cfg2 = (q, r, s, lam, L_over_M)
    print(f"  rho={rho:.2f}: ind-prefix min max_p = {best_p_indpref:.5f} (cfg={None if best_cfg1 is None else np.round(best_cfg1,3)}) | 1bit-rho-prefix min max_p = {best_p_rhopref:.5f} (cfg={None if best_cfg2 is None else np.round(best_cfg2,3)})", flush=True)
