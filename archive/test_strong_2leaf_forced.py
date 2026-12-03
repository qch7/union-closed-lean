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

def eval_C_pair(mu0, mu1, n):
    B = mu0.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    m0 = [None] * (n + 1); m1 = [None] * (n + 1); m0[n] = mu0; m1[n] = mu1
    for k in range(n - 1, -1, -1):
        m0[k] = m0[k + 1].view(B, 1 << k, 2).sum(dim=2)
        m1[k] = m1[k + 1].view(B, 1 << k, 2).sum(dim=2)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        q0 = torch.where(m0[k] > 1e-15, m0[k + 1].view(B, K, 2)[:, :, 1] / torch.where(m0[k] > 1e-15, m0[k], torch.ones_like(m0[k])), torch.zeros_like(m0[k]))
        q1 = torch.where(m1[k] > 1e-15, m1[k + 1].view(B, K, 2)[:, :, 1] / torch.where(m1[k] > 1e-15, m1[k], torch.ones_like(m1[k])), torch.zeros_like(m1[k]))
        x = q0[:, :, None].expand(B, K, K); y = q1[:, None, :].expand(B, K, K)
        mx = torch.maximum(x, y); mn = torch.minimum(x, y)
        xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
        hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                         -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
        C4 = C.view(B, K, 2, K, 2)
        C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return C[:, 0, 0]

def attack_2leaf_case(m, case_name, a_range, b_range, B=512, steps=1200, seed=1):
    N = 1 << m; N2 = N // 2
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    rng = np.random.default_rng(seed); torch.manual_seed(seed)

    # Parameterize nu0 = (1-a)*alpha0 + a*alpha1, nu1 = (1-b)*beta0 + b*beta1
    # so a in a_range, b in b_range are GUARANTEED!
    ma0 = np.ones((B, N2)); ma1 = np.ones((B, N2))
    mb0 = np.ones((B, N2)); mb1 = np.ones((B, N2))
    for k in range(B // 4, B):
        for arr in (ma0, ma1, mb0, mb1):
            p = (rng.random(N2) < rng.uniform(0.3, 0.9)).astype(np.float64)
            if p.sum() < 1: p[-1] = 1.0
            arr[k] = p
    # Seed explicit zero-coordinate & misaligned supports in first 64 slots!
    if m == 3:
        for k in range(16):
            ma0[k] = [1,0,0,0]; ma1[k] = [1,0,0,1] # {000, 100, 111}
            mb0[k] = [1,0,1,0]; mb1[k] = [0,0,0,1] # {000, 010, 111}
        for k in range(16, 32):
            ma0[k] = [1,1,0,1]; ma1[k] = [0,0,0,1] # {000, 001, 011, 111}
            mb0[k] = [1,0,1,0]; mb1[k] = [1,0,1,1] # misaligned
        for k in range(32, 48):
            # zero bit-1 in nu0 (if a_range allows 0)
            ma0[k] = [1,0,1,1]; ma1[k] = [0,0,0,1]
            mb0[k] = [1,1,0,0]; mb1[k] = [1,1,0,1]

    ma0_t = torch.tensor(ma0); ma1_t = torch.tensor(ma1)
    mb0_t = torch.tensor(mb0); mb1_t = torch.tensor(mb1)
    la0 = (torch.randn((B, N2), dtype=torch.float64)*1.5).requires_grad_(True)
    la1 = (torch.randn((B, N2), dtype=torch.float64)*1.5).requires_grad_(True)
    lb0 = (torch.randn((B, N2), dtype=torch.float64)*1.5).requires_grad_(True)
    lb1 = (torch.randn((B, N2), dtype=torch.float64)*1.5).requires_grad_(True)
    la = (torch.randn(B, dtype=torch.float64)*0.8).requires_grad_(True)
    lb = (torch.randn(B, dtype=torch.float64)*0.8).requires_grad_(True)
    lq = (torch.randn(B, dtype=torch.float64)*0.8).requires_grad_(True)
    opt = torch.optim.Adam([la0, la1, lb0, lb1, la, lb, lq], lr=0.04)

    best_mp = 9.0; best_cfg = None
    for step in range(steps):
        opt.zero_grad()
        def sm(l, mk):
            e = torch.exp(l - l.max(dim=1, keepdim=True).values) * mk
            return e / e.sum(dim=1, keepdim=True)
        a0 = sm(la0, ma0_t); a1 = sm(la1, ma1_t)
        b0 = sm(lb0, mb0_t); b1 = sm(lb1, mb1_t)
        a = a_range[0] + (a_range[1] - a_range[0]) * torch.sigmoid(la)
        b = b_range[0] + (b_range[1] - b_range[0]) * torch.sigmoid(lb)
        q = torch.sigmoid(lq)
        nu0 = torch.cat([(1 - a[:, None]) * a0, a[:, None] * a1], dim=1)
        nu1 = torch.cat([(1 - b[:, None]) * b0, b[:, None] * b1], dim=1)

        v0, H0 = eval_jensen_padded_L1_and_H(nu0, m)
        v1, H1 = eval_jensen_padded_L1_and_H(nu1, m)
        C01 = eval_C_pair(nu0, nu1, m)
        v_root = C01 - torch.minimum(H0, H1)
        v_nt = 0.05 - torch.maximum(H0, H1)
        viol = torch.maximum(torch.maximum(v0, v1), torch.maximum(v_root, v_nt))

        p0 = nu0 @ bmat; p1 = nu1 @ bmat
        pm = (1 - q[:, None]) * p0 + q[:, None] * p1
        mp = pm.max(dim=1).values
        pen = 10.0 if step < 300 else (60.0 if step < 750 else 300.0)
        loss = (mp + pen * torch.clamp(viol + 1e-6, min=0.0) + 0.5 * pen * torch.clamp(viol, min=0.0)**2).sum()
        loss.backward(); opt.step()
        if step == 750:
            for g in opt.param_groups: g['lr'] = 0.01
        elif step == 1000:
            for g in opt.param_groups: g['lr'] = 0.002
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                feas = viol <= 1e-5
                if feas.any():
                    fm = torch.where(feas, mp, torch.full_like(mp, 9.0))
                    bi = int(torch.argmin(fm).item())
                    if fm[bi].item() < best_mp:
                        best_mp = fm[bi].item()
                        best_cfg = (nu0[bi].clone(), nu1[bi].clone(), q[bi].item(), C01[bi].item(), H0[bi].item(), H1[bi].item(), viol[bi].item())

    print(f"m={m} [{case_name}]: BEST suffix max_p = {best_mp:.6f}", flush=True)
    if best_cfg is not None:
        nu0, nu1, q, C01, H0, H1, vl = best_cfg
        p0 = (nu0 @ bmat).numpy(); p1 = (nu1 @ bmat).numpy(); pm = (1-q)*p0 + q*p1
        print(f"  q={q:.4f}, C={C01:.5f}, H0={H0:.5f}, H1={H1:.5f}, viol={vl:.2e}")
        print(f"  p0={np.round(p0,4)}, p1={np.round(p1,4)}, pm={np.round(pm,4)}")
        if best_mp < 0.505:
            print(f"  nu0={[(bin(u)[2:].zfill(m), round(nu0[u].item(),4)) for u in range(N) if nu0[u]>1e-4]}")
            print(f"  nu1={[(bin(u)[2:].zfill(m), round(nu1[u].item(),4)) for u in range(N) if nu1[u]>1e-4]}")
    return best_mp

print("=== FORCED CASE II & CASE III ATTACK ON STRONG 2-LEAF THEOREM ===", flush=True)
attack_2leaf_case(3, "Case II: a in [0, 0.45], b in [0.55, 0.99]", (0.0, 0.45), (0.55, 0.99), B=512, steps=1200, seed=11)
attack_2leaf_case(3, "Case III: a, b in [0.0, 0.45]", (0.0, 0.45), (0.0, 0.45), B=512, steps=1200, seed=12)
attack_2leaf_case(4, "Case II: a in [0, 0.45], b in [0.55, 0.99]", (0.0, 0.45), (0.55, 0.99), B=384, steps=1000, seed=13)
attack_2leaf_case(4, "Case III: a, b in [0.0, 0.45]", (0.0, 0.45), (0.0, 0.45), B=384, steps=1000, seed=14)
