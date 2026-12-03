import math, numpy as np, torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x), -xc*torch.log2(xc) - (1-xc)*torch.log2(1-xc))

def h_s(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

def eval_stateless_rule(mu, n, rule="greedy"):
    """
    Evaluate stateless causal coupling H_lb(mu) for:
      - 'greedy': a00 = clip(0.5, max(0, 1-x-y), 1-max(x,y))  [MAX bit entropy at every step!]
      - 'thresh_ind': a00 = (1-x)(1-y) if max(x,y) < 0.5 else 1-max(x,y)
      - 'thresh_rho': a00 = (1-rho)*(1-x)*(1-y) + rho*(1-max(x,y)) if max(x,y) < 0.5 else 1-max(x,y)
    """
    B = mu.shape[0]; N = 1 << n
    P = torch.ones((B, 1, 1), dtype=torch.float64)
    H_lb = torch.zeros(B, dtype=torch.float64)
    for k in range(n):
        K = 1 << k; rem = N // (2 * K)
        m_k1 = mu.view(B, 2*K, rem).sum(dim=2).view(B, K, 2)
        m_k = m_k1.sum(dim=2)
        q = m_k1[:, :, 1] / torch.where(m_k > 1e-15, m_k, torch.ones_like(m_k))
        x = q[:, :, None].expand(B, K, K)
        y = q[:, None, :].expand(B, K, K)
        mx = torch.maximum(x, y)
        if rule == "greedy":
            t_lo = torch.clamp(1.0 - x - y, min=0.0)
            t_hi = 1.0 - mx
            a00 = torch.minimum(torch.maximum(torch.full_like(x, 0.5), t_lo), t_hi)
        elif rule == "thresh_ind":
            a00 = torch.where(mx < 0.5, (1.0 - x)*(1.0 - y), 1.0 - mx)
        elif rule == "thresh_rho90":
            rho = 0.90
            a00 = torch.where(mx < 0.5, (1.0 - rho)*(1.0 - x)*(1.0 - y) + rho*(1.0 - mx), 1.0 - mx)
        elif rule == "thresh_rho99":
            rho = 0.99
            a00 = torch.where(mx < 0.5, (1.0 - rho)*(1.0 - x)*(1.0 - y) + rho*(1.0 - mx), 1.0 - mx)
        H_lb = H_lb + torch.sum(P * h_t(1.0 - a00), dim=(1, 2))
        if k < n - 1:
            a01 = torch.clamp((1.0 - x) - a00, min=0.0)
            a10 = torch.clamp((1.0 - y) - a00, min=0.0)
            a11 = torch.clamp(a00 + x + y - 1.0, min=0.0)
            Pn = torch.empty((B, K, 2, K, 2), dtype=torch.float64)
            Pn[:,:,0,:,0] = P * a00; Pn[:,:,0,:,1] = P * a01
            Pn[:,:,1,:,0] = P * a10; Pn[:,:,1,:,1] = P * a11
            P = Pn.reshape(B, 2*K, 2*K)
    return H_lb

def eval_filtered_Dprime(mu, n, mode="q_lt_half"):
    """
    Exact filtered first-order derivative around comonotonicity:
      sum_{k, s: m(s0)>0, m(s1)>0} mu(s) * w(q_k(s)) * (C(mu_{s0}, mu_{s1}) - H(mu_{s1}))
    Wait: for general (non-uniform) mu, the exact derivative of H_{1 - eps*phi(q)} is:
      sum mu(s) * phi(q) * q*(1-q) * [ log2((1-q)/q) - (H(s0) + H(s1) - 2*C(s0, s1)) ]
    which for UNIFORM mu equals 2 * sum mu(s) * phi(q) * q*(1-q) * (C(s0, s1) - H(s1))!
    """
    B = mu.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1): ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    total = torch.zeros(B, dtype=torch.float64)
    for k in range(n-1, -1, -1):
        K = 1 << k
        m0 = ms[k+1].view(B, K, 2)[:,:,0]; m1 = ms[k+1].view(B, K, 2)[:,:,1]
        mk = ms[k]
        q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        active = (m0 > 1e-12) & (m1 > 1e-12)
        idx0 = torch.arange(0, 2*K, 2); idx1 = torch.arange(1, 2*K, 2)
        C01 = C[:, idx0, idx1]; H0 = C[:, idx0, idx0]; H1 = C[:, idx1, idx1]
        qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        term = torch.log2((1.0 - qc) / qc) - (H0 + H1 - 2.0 * C01)
        if mode == "q_lt_half":
            w = torch.where(q < 0.5 - 1e-12, q*(1.0 - q), torch.zeros_like(q))
        elif mode == "half_minus_q":
            w = torch.clamp(0.5 - q, min=0.0) * q * (1.0 - q)
        total = total + torch.sum(torch.where(active, mk * w * term, torch.zeros_like(term)), dim=1)
        if k > 0:
            x = q[:,:,None].expand(B,K,K); y = q[:,None,:].expand(B,K,K)
            mx = torch.maximum(x, y); mn = torch.minimum(x, y)
            hb = h_t(mx)
            C4 = C.view(B, K, 2, K, 2)
            C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return total

# TEST 1: EXHAUSTIVE over ALL 2,303 subsets of {0,1}^4 with max_p < 0.50!
n = 4; N = 16
masks = torch.arange(1, 1 << N, dtype=torch.int64)
bits = ((masks[:, None] >> torch.arange(N)[None, :]) & 1).to(torch.float64)
sizes = bits.sum(dim=1)
bits = bits[sizes >= 2]; sizes = sizes[sizes >= 2]
mu_all = bits / sizes[:, None]
idx_a = torch.arange(N)
bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
max_p = torch.matmul(mu_all, bmat).max(dim=1).values
low = max_p < 0.50 - 1e-9
mu_low = mu_all[low]; mp_low = max_p[low]
H0_low = -torch.sum(mu_low * torch.log2(torch.clamp(mu_low, min=1e-15)), dim=1)

print(f"=== TEST 1: EXHAUSTIVE ALL {len(mu_low)} subsets of {{0,1}}^4 with max_p < 0.50 ===", flush=True)
for rule in ["greedy", "thresh_ind", "thresh_rho90", "thresh_rho99"]:
    Hlb = eval_stateless_rule(mu_low, 4, rule=rule)
    diff = Hlb - H0_low
    fail = diff <= 1e-9
    if fail.any():
        bi = torch.where(fail)[0][torch.argmin(mp_low[fail])].item()
        print(f"  {rule:14s}: FAILS={fail.sum().item():4d}, min max_p={mp_low[bi].item():.6f}, min diff={diff.min().item():+.6f}")
    else:
        print(f"  {rule:14s}: ZERO FAILURES BELOW 0.50!! min (Hlb - H0) = {diff.min().item():+.6f}")

for mode in ["q_lt_half", "half_minus_q"]:
    dp = eval_filtered_Dprime(mu_low, 4, mode=mode)
    fail = dp <= 1e-9
    if fail.any():
        bi = torch.where(fail)[0][torch.argmin(mp_low[fail])].item()
        print(f"  filt_{mode:12s}: FAILS={fail.sum().item():4d}, min max_p={mp_low[bi].item():.6f}, min dp={dp.min().item():+.6f}")
    else:
        print(f"  filt_{mode:12s}: ZERO FAILURES BELOW 0.50!! min dp = {dp.min().item():+.6f}")

# TEST 2: MOFFAT (non-uniform AND uniform) + S_K (one-hot K-branch) + 2-branch uniform subset!
print("\n=== TEST 2: Asymptotic Large-N Tests (Moffat, S_K, 2-branch uniform) ===", flush=True)
def rule_bit(x, y, rule):
    mx = max(x, y)
    if rule == "greedy":
        a00 = min(max(0.5, max(0.0, 1.0-x-y)), 1.0-mx)
    elif rule == "thresh_ind":
        a00 = (1-x)*(1-y) if mx < 0.5 else 1.0 - mx
    elif rule == "thresh_rho99":
        a00 = (0.01*(1-x)*(1-y) + 0.99*(1-mx)) if mx < 0.5 else 1.0 - mx
    return a00, h_s(1.0 - a00)

# 2A: Non-uniform Moffat: (1-lam)*({0}xBern(q)^M) + lam*({1}x1^M)
for rule in ["greedy", "thresh_ind", "thresh_rho99"]:
    best_p = 1.0; best_c = None
    for q in np.linspace(0.01, 0.49, 49):
        for lam in np.linspace(0.01, 0.49, 49):
            mp = max(lam, (1-lam)*q + lam)
            if mp >= best_p: continue
            a00_0, _ = rule_bit(lam, lam, rule)
            _, hqq = rule_bit(q, q, rule)
            # Hlb / M = a00_0 * hqq, H0 / M = (1 - lam) * h(q)
            if a00_0 * hqq <= (1 - lam) * h_s(q) + 1e-12:
                best_p = mp; best_c = (q, lam)
    print(f"  Non-uniform Moffat [{rule:12s}]: min max_p = {best_p:.6f} (cfg={best_c})")

# 2B: S_K one-hot K-branch uniform with q = 0.99999!
for rule in ["greedy", "thresh_ind", "thresh_rho99"]:
    print(f"  S_K uniform (q=0.99999) [{rule:12s}]:", end="")
    for K in [2, 3, 5, 10]:
        # Since q = 0.99999 > 0.5, inside SAME branch a00 = 1-q => H_same = h(q) (ZERO LOSS!!)
        # Across DIFF branches: H_diff = 2*h(q) (HUGE GAIN!!)
        # So H_lb / H0 = p_same * 1 + (1 - p_same) * 2 = 2 - p_same >= 1 ALWAYS!!
        p_diag = 1.0; p_same = 0.0
        for b in range(1, K):
            x = 1.0 / (K - b + 1)
            a00, _ = rule_bit(x, x, rule)
            a11 = max(0.0, a00 + 2*x - 1.0)
            p_same += p_diag * a11
            p_diag *= a00
        p_same += p_diag
        print(f" K={K}:{2-p_same:.4f}", end="")
    print()

# 2C: Test 2's 2-branch uniform subset S0={0}xBin(M,q)xBin(L,r), S1={1}x{1^M}xBin(L,s)
q_g = np.linspace(0.01, 0.49, 49)[:, None, None]
r_g = np.linspace(0.0, 0.49, 50)[None, :, None]
s_g = np.linspace(0.01, 0.99, 99)[None, None, :]
def h_np(x):
    xc = np.clip(x, 1e-15, 1-1e-15)
    return np.where((x<1e-15)|(x>1-1e-15), 0.0, -xc*np.log2(xc)-(1-xc)*np.log2(1-xc))
hq, hr, hs = h_np(q_g), h_np(r_g), h_np(s_g)
valid = hs > hr + 1e-6
LM = np.where(valid, hq / np.where(valid, hs - hr, 1.0), np.nan)
H0_M = LM * hs
for rule in ["greedy", "thresh_ind", "thresh_rho99"]:
    def Hbit_np(x, y):
        mx = np.maximum(x, y)
        if rule == "greedy":
            a00 = np.minimum(np.maximum(0.5, np.maximum(0.0, 1.0-x-y)), 1.0-mx)
        elif rule == "thresh_ind":
            a00 = np.where(mx < 0.5, (1-x)*(1-y), 1.0-mx)
        elif rule == "thresh_rho99":
            a00 = np.where(mx < 0.5, 0.01*(1-x)*(1-y) + 0.99*(1-mx), 1.0-mx)
        return h_np(1.0 - a00)
    E00 = Hbit_np(q_g, q_g) + LM * Hbit_np(r_g, r_g)
    E01 = LM * Hbit_np(r_g, s_g)
    E11 = LM * Hbit_np(s_g, s_g)
    best1 = 1.0; best2 = 1.0
    for lam in np.linspace(0.01, 0.49, 49):
        mp = np.maximum(lam, np.maximum((1-lam)*q_g + lam, (1-lam)*r_g + lam*s_g))
        # ind prefix:
        Hlb1 = (1-lam)**2*E00 + 2*lam*(1-lam)*E01 + lam**2*E11
        m1 = valid & (Hlb1 <= H0_M + 1e-12)
        if np.any(m1): best1 = min(best1, float(np.min(mp[m1])))
        # 1-bit rule prefix:
        a00, _ = rule_bit(lam, lam, rule)
        a01 = (1-lam) - a00; a11 = lam - a01
        Hlb2 = a00*E00 + 2*a01*E01 + a11*E11
        m2 = valid & (Hlb2 <= H0_M + 1e-12)
        if np.any(m2): best2 = min(best2, float(np.min(mp[m2])))
    print(f"  2-branch uniform [{rule:12s}]: ind-pref min max_p = {best1:.6f} | 1bit-pref min max_p = {best2:.6f}")
