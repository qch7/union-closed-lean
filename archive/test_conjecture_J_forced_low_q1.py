import math, numpy as np, torch

torch.set_num_threads(4)

def eval_jensen_padded_L1_and_H(mu, n):
    B = mu.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    max_v = torch.full((B,), -1e9, dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        m0 = m2[:, :, 0]; m1 = m2[:, :, 1]; mk = ms[k]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2 * K, 2); idx1 = torch.arange(1, 2 * K, 2)
        C01 = C[:, idx0, idx1]; H0 = H[:, idx0]; H1 = H[:, idx1]
        lr = torch.log2(torch.clamp(m1, min=1e-30) / torch.clamp(m0, min=1e-30))
        vA = torch.where(active, C01 - H1, torch.full_like(C01, -1e9))
        vB = torch.where(active, C01 - H0 - lr, torch.full_like(C01, -1e9))
        max_v = torch.maximum(max_v, torch.maximum(vA, vB).max(dim=1).values)
        q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q),
                         -qc * torch.log2(qc) - (1.0 - qc) * torch.log2(1.0 - qc))
        H2 = H.view(B, K, 2)
        H = hq + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
        if k > 0:
            x = q[:, :, None].expand(B, K, K); y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y); mn = torch.minimum(x, y)
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                             -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
            C4 = C.view(B, K, 2, K, 2)
            C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_v, H[:, 0]

def attack_forced_low_q1(n, q1_min=0.05, q1_max=0.47, B=512, steps=1200, seed=77):
    N = 1 << n
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Parameterize mu directly via (q1 in [q1_min, q1_max], mu0 on {0,1}^{n-1}, mu1 on {0,1}^{n-1})!
    # That GUARANTEES q1 is strictly inside (q1_min, q1_max), preventing trivial 2-point collapse!
    N2 = N // 2
    m0_mask = np.ones((B, N2), dtype=np.float64)
    m1_mask = np.ones((B, N2), dtype=np.float64)
    for b in range(B // 4, B):
        d0 = rng.uniform(0.3, 0.9); d1 = rng.uniform(0.2, 0.85)
        p0 = (rng.random(N2) < d0).astype(np.float64)
        p1 = (rng.random(N2) < d1).astype(np.float64)
        if p0.sum() < 2: p0[0] = p0[-1] = 1.0
        if p1.sum() < 1: p1[-1] = 1.0
        m0_mask[b] = p0; m1_mask[b] = p1
    # Also seed misaligned UC pairs in b = 0..31!
    if n == 4:
        # nu0 = {000, 100, 111}, nu1 = {000, 010, 111}
        for b in range(16):
            m0_mask[b] = [1,0,0,0,1,0,0,1]
            m1_mask[b] = [1,0,1,0,0,0,0,1]
        for b in range(16, 32):
            m0_mask[b] = [1,0,0,0,1,1,0,1]
            m1_mask[b] = [1,0,1,1,0,0,0,1]

    m0_t = torch.tensor(m0_mask); m1_t = torch.tensor(m1_mask)
    l0 = (torch.randn((B, N2), dtype=torch.float64) * 1.5).requires_grad_(True)
    l1 = (torch.randn((B, N2), dtype=torch.float64) * 1.5).requires_grad_(True)
    lq = (torch.randn(B, dtype=torch.float64) * 0.8).requires_grad_(True)
    opt = torch.optim.Adam([l0, l1, lq], lr=0.04)

    best_mp = 9.0; best_mu = None; best_q = None; best_v = None
    for step in range(steps):
        opt.zero_grad()
        e0 = torch.exp(l0 - l0.max(dim=1, keepdim=True).values) * m0_t
        mu0 = e0 / e0.sum(dim=1, keepdim=True)
        e1 = torch.exp(l1 - l1.max(dim=1, keepdim=True).values) * m1_t
        mu1 = e1 / e1.sum(dim=1, keepdim=True)
        q1 = q1_min + (q1_max - q1_min) * torch.sigmoid(lq)
        mu = torch.cat([(1 - q1[:, None]) * mu0, q1[:, None] * mu1], dim=1)

        viol, H = eval_jensen_padded_L1_and_H(mu, n)
        p = mu @ bmat
        mp = p.max(dim=1).values # since q1 <= q1_max < 0.5, this is max_{j>=2} p_j if < 0.5!
        pen = 10.0 if step < 300 else (60.0 if step < 700 else 300.0)
        loss = (mp + pen * torch.clamp(viol + 1e-6, min=0.0) + 0.5 * pen * torch.clamp(viol, min=0.0)**2).sum()
        loss.backward(); opt.step()
        if step == 700:
            for g in opt.param_groups: g['lr'] = 0.01
        elif step == 1000:
            for g in opt.param_groups: g['lr'] = 0.002
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                feas = viol <= 1e-6
                if feas.any():
                    fm = torch.where(feas, mp, torch.full_like(mp, 9.0))
                    bi = int(torch.argmin(fm).item())
                    if fm[bi].item() < best_mp:
                        best_mp = fm[bi].item()
                        best_mu = mu[bi].detach().clone()
                        best_q = q1[bi].item()
                        best_v = viol[bi].item()

    p_best = (best_mu @ bmat).numpy()
    print(f"n={n} (FORCED q1 in [{q1_min},{q1_max}]): BEST feasible max_p = {best_mp:.6f} (q1={best_q:.5f}, viol={best_v:.2e})")
    print(f"  p = {np.round(p_best, 5)}")
    mu0_b = best_mu[:N2] / (1 - best_q)
    mu1_b = best_mu[N2:] / best_q
    bmat2 = bmat[:N2, 1:]
    print(f"  p(mu0) = {np.round((mu0_b @ bmat2).numpy(), 5)}, p(mu1) = {np.round((mu1_b @ bmat2).numpy(), 5)}")
    nz0 = [(bin(u)[2:].zfill(n-1), round(mu0_b[u].item(), 5)) for u in range(N2) if mu0_b[u].item() > 1e-4]
    nz1 = [(bin(u)[2:].zfill(n-1), round(mu1_b[u].item(), 5)) for u in range(N2) if mu1_b[u].item() > 1e-4]
    print(f"  mu0 (|S|={len(nz0)}): {nz0}")
    print(f"  mu1 (|S|={len(nz1)}): {nz1}")
    return best_mp, best_mu

print("=== FORCED LOW-q1 ATTACK ON EXACT (Jensen-Padded-L1) ===", flush=True)
attack_forced_low_q1(3, q1_min=0.05, q1_max=0.47, B=384, steps=1000, seed=71)
attack_forced_low_q1(4, q1_min=0.05, q1_max=0.47, B=512, steps=1200, seed=72)
attack_forced_low_q1(4, q1_min=0.25, q1_max=0.49, B=512, steps=1200, seed=73)
attack_forced_low_q1(5, q1_min=0.10, q1_max=0.47, B=384, steps=1000, seed=74)
