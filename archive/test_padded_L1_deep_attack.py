import math, numpy as np, torch

def eval_padded_L1_como(mu, n):
    B = mu.shape[0]
    N = 1 << n
    log_mu = torch.log2(torch.clamp(mu, min=1e-30))
    C_pad = torch.clamp(log_mu[:, :, None] - log_mu[:, None, :], min=0.0)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None] * (n + 1)
    ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    max_viol = torch.full((B,), -1e9, dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m0 = ms[k + 1].view(B, K, 2)[:, :, 0]
        m1 = ms[k + 1].view(B, K, 2)[:, :, 1]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2 * K, 2)
        idx1 = torch.arange(1, 2 * K, 2)
        viol_k = torch.where(active, C_pad[:, idx0, idx1] - H[:, idx1], torch.full_like(H[:, idx1], -1e9))
        max_viol = torch.maximum(max_viol, viol_k.max(dim=1).values)
        if k > 0:
            mk = ms[k]
            q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
            qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
            hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q), -qc*torch.log2(qc) - (1-qc)*torch.log2(1-qc))
            H2 = H.view(B, K, 2)
            H = hq + (1.0 - q)*H2[:, :, 0] + q*H2[:, :, 1]
            x = q[:, :, None].expand(B, K, K)
            y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y); mn = torch.minimum(x, y)
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx), -xc*torch.log2(xc) - (1-xc)*torch.log2(1-xc))
            C4 = C_pad.view(B, K, 2, K, 2)
            C_pad = hb + (1.0-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_viol

def eval_C_and_H_pair(mu0, mu1, n):
    """Differentiable C(mu0, mu1), H(mu0), H(mu1) for batches (B, 2^n)."""
    B = mu0.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H0 = -torch.sum(mu0 * torch.log2(torch.clamp(mu0, min=1e-30)), dim=1)
    H1 = -torch.sum(mu1 * torch.log2(torch.clamp(mu1, min=1e-30)), dim=1)
    m0 = [None]*(n+1); m1 = [None]*(n+1)
    m0[n] = mu0; m1[n] = mu1
    for k in range(n-1, -1, -1):
        m0[k] = m0[k+1].view(B, 1<<k, 2).sum(dim=2)
        m1[k] = m1[k+1].view(B, 1<<k, 2).sum(dim=2)
    for k in range(n-1, -1, -1):
        K = 1 << k
        q0 = torch.where(m0[k]>1e-15, m0[k+1].view(B,K,2)[:,:,1]/torch.where(m0[k]>1e-15, m0[k], torch.ones_like(m0[k])), torch.zeros_like(m0[k]))
        q1 = torch.where(m1[k]>1e-15, m1[k+1].view(B,K,2)[:,:,1]/torch.where(m1[k]>1e-15, m1[k], torch.ones_like(m1[k])), torch.zeros_like(m1[k]))
        x = q0[:, :, None].expand(B, K, K)
        y = q1[:, None, :].expand(B, K, K)
        mx = torch.maximum(x, y); mn = torch.minimum(x, y)
        xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
        hb = torch.where((mx<1e-12)|(mx>1-1e-12), torch.zeros_like(mx), -xc*torch.log2(xc) - (1-xc)*torch.log2(1-xc))
        C4 = C.view(B, K, 2, K, 2)
        C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return C[:, 0, 0], H0, H1

# TEST 1: EXHAUSTIVE over ALL 247 masks of n = 3 for (Padded-L1-como)!
print("=== TEST 1: ALL 247 masks of n=3 for (Padded-L1-como) ===", flush=True)
n = 3; N = 8
idx = torch.arange(N)
bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
masks_list = []
for mask in range(1, 256):
    if bin(mask).count('1') >= 2:
        masks_list.append([(mask >> u) & 1 for u in range(N)])
masks = torch.tensor(masks_list, dtype=torch.float64)
B = len(masks)
torch.manual_seed(1)
logits = torch.randn((B, N), dtype=torch.float64) * 1.0
logits.requires_grad_(True)
opt = torch.optim.Adam([logits], lr=0.04)
best_mp = 1.0; best_mu = None
for step in range(600):
    opt.zero_grad()
    ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
    mu = ex / ex.sum(dim=1, keepdim=True)
    viol = eval_padded_L1_como(mu, n)
    mp = torch.matmul(mu, bmat).max(dim=1).values
    pen = 10.0 if step < 200 else (50.0 if step < 400 else 200.0)
    loss = (mp + pen * torch.clamp(viol + 1e-5, min=0.0)).sum()
    loss.backward(); opt.step()
    with torch.no_grad():
        feas = viol <= 1e-6
        if feas.any():
            f_mp = torch.where(feas, mp, torch.full_like(mp, 9.0))
            bi = int(torch.argmin(f_mp).item())
            if f_mp[bi].item() < best_mp:
                best_mp = f_mp[bi].item(); best_mu = mu[bi].detach().clone()
print(f"  n=3 ALL 247 masks: best feasible max_p = {best_mp:.6f}", flush=True)

# TEST 2: CRITICAL M -> INF BLOCK-MIXTURE ATTACK ON (Padded-L1-como)!!
# Optimize pairs (nu0, nu1) on {0,1}^m (m = 2, 3, 4) + lam in (0, 0.5) such that:
#   1. nu0 satisfies (Padded-L1-como)
#   2. nu1 satisfies (Padded-L1-como)
#   3. C(nu0, nu1) <= min(H(nu0), H(nu1))   [the EXACT M->inf root condition for Padded-L1-como!!]
#   Minimize max(lam, max_j ((1-lam)*p_j(nu0) + lam*p_j(nu1)))!!
# WAIT: Also test WITHOUT requiring lam >= p_pref (i.e., minimize min_{lam in (0,1)} max_j ((1-lam)*p_j(nu0) + lam*p_j(nu1)))!
print("\n=== TEST 2: M->inf 2-branch block mixture (nu0, nu1) on m=2, 3, 4 for (Padded-L1-como) ===", flush=True)
for m in [2, 3, 4]:
    N = 1 << m
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    B = 256
    rng = np.random.default_rng(99 + m)
    torch.manual_seed(99 + m)
    m0_mask = torch.ones((B, N), dtype=torch.float64)
    m1_mask = torch.ones((B, N), dtype=torch.float64)
    # Include the exact Checkpoint-5 m=3 support {000,011,101,110,111} and {000,010,100,111} if m==3!
    if m == 3:
        for b in range(32):
            m0_mask[b] = torch.tensor([1,0,0,1,0,1,1,1], dtype=torch.float64)
            m1_mask[b] = torch.tensor([1,0,1,0,1,0,0,1], dtype=torch.float64)
    for b in range(64, B):
        p0 = (rng.random(N) < 0.65).astype(np.float64)
        p1 = (rng.random(N) < 0.65).astype(np.float64)
        if p0.sum() < 2: p0[0] = p0[-1] = 1.0
        if p1.sum() < 2: p1[0] = p1[-1] = 1.0
        m0_mask[b] = torch.tensor(p0); m1_mask[b] = torch.tensor(p1)

    l0 = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    l1 = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    llam = (torch.randn(B, dtype=torch.float64) * 0.5).requires_grad_(True)
    opt = torch.optim.Adam([l0, l1, llam], lr=0.05)

    best_mp_full = 1.0; best_cfg_full = None
    best_mp_suf = 1.0; best_cfg_suf = None
    for step in range(500):
        opt.zero_grad()
        e0 = torch.exp(l0 - l0.max(dim=1, keepdim=True).values) * m0_mask
        nu0 = e0 / e0.sum(dim=1, keepdim=True)
        e1 = torch.exp(l1 - l1.max(dim=1, keepdim=True).values) * m1_mask
        nu1 = e1 / e1.sum(dim=1, keepdim=True)
        lam = torch.sigmoid(llam) # in (0, 1)

        v0 = eval_padded_L1_como(nu0, m)
        v1 = eval_padded_L1_como(nu1, m)
        C01, H0, H1 = eval_C_and_H_pair(nu0, nu1, m)
        v_root = C01 - torch.minimum(H0, H1)
        viol = torch.maximum(torch.maximum(v0, v1), v_root)

        p0 = torch.matmul(nu0, bmat)
        p1 = torch.matmul(nu1, bmat)
        p_mix = (1 - lam[:, None]) * p0 + lam[:, None] * p1
        mp_suf = p_mix.max(dim=1).values
        mp_full = torch.maximum(lam, mp_suf)

        pen = 8.0 if step < 150 else (40.0 if step < 350 else 150.0)
        # First half of batch minimizes mp_full, second half minimizes mp_suf!
        obj = torch.where(torch.arange(B) < B//2, mp_full, mp_suf)
        loss = (obj + pen * torch.clamp(viol + 1e-5, min=0.0)).sum()
        loss.backward(); opt.step()

        with torch.no_grad():
            feas = viol <= 1e-5
            if feas.any():
                ff = torch.where(feas, mp_full, torch.full_like(mp_full, 9.0))
                bi = int(torch.argmin(ff).item())
                if ff[bi].item() < best_mp_full:
                    best_mp_full = ff[bi].item()
                    best_cfg_full = (nu0[bi].clone(), nu1[bi].clone(), lam[bi].item(), C01[bi].item(), H0[bi].item(), H1[bi].item())
                fs = torch.where(feas, mp_suf, torch.full_like(mp_suf, 9.0))
                bj = int(torch.argmin(fs).item())
                if fs[bj].item() < best_mp_suf:
                    best_mp_suf = fs[bj].item()
                    best_cfg_suf = (nu0[bj].clone(), nu1[bj].clone(), lam[bj].item(), C01[bj].item(), H0[bj].item(), H1[bj].item())

    print(f"  m={m}: best full max(lam, p_mix) = {best_mp_full:.6f} | best suffix-only p_mix = {best_mp_suf:.6f}", flush=True)
    if best_cfg_suf is not None and best_mp_suf < 0.499:
        nu0, nu1, lam, C01, H0, H1 = best_cfg_suf
        print(f"    *** SUFFIX < 0.50 FOUND!! *** lam={lam:.4f}, C={C01:.5f}, H0={H0:.5f}, H1={H1:.5f}")
        print(f"    p0={np.round((nu0@bmat).numpy(),4)}, p1={np.round((nu1@bmat).numpy(),4)}, p_mix={np.round(((1-lam)*(nu0@bmat)+lam*(nu1@bmat)).numpy(),4)}")
        print(f"    nu0={[(bin(u)[2:].zfill(m), round(nu0[u].item(),4)) for u in range(N) if nu0[u]>1e-4]}")
        print(f"    nu1={[(bin(u)[2:].zfill(m), round(nu1[u].item(),4)) for u in range(N) if nu1[u]>1e-4]}")
