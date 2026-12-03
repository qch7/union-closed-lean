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

print("=== 1. STRONG 2-LEAF ATTACK ON EXACT (Jensen-Padded-L1) for m = 3, 4 ===", flush=True)
for m in [3, 4]:
    N = 1 << m
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    B = 384
    rng = np.random.default_rng(700 + m)
    torch.manual_seed(700 + m)
    m0_mask = np.ones((B, N), dtype=np.float64)
    m1_mask = np.ones((B, N), dtype=np.float64)
    for b in range(B // 3, B):
        d0 = rng.uniform(0.3, 0.8); d1 = rng.uniform(0.3, 0.8)
        p0 = (rng.random(N) < d0).astype(np.float64)
        p1 = (rng.random(N) < d1).astype(np.float64)
        if p0.sum() < 2: p0[0] = p0[-1] = 1.0
        if p1.sum() < 2: p1[0] = p1[-1] = 1.0
        m0_mask[b] = p0; m1_mask[b] = p1
    m0_t = torch.tensor(m0_mask); m1_t = torch.tensor(m1_mask)
    l0 = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    l1 = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    lq = (torch.randn(B, dtype=torch.float64) * 0.7).requires_grad_(True)
    opt = torch.optim.Adam([l0, l1, lq], lr=0.04)

    best_suf = 9.0; best_full = 9.0; w_suf = None
    for step in range(900):
        opt.zero_grad()
        e0 = torch.exp(l0 - l0.max(dim=1, keepdim=True).values) * m0_t
        nu0 = e0 / e0.sum(dim=1, keepdim=True)
        e1 = torch.exp(l1 - l1.max(dim=1, keepdim=True).values) * m1_t
        nu1 = e1 / e1.sum(dim=1, keepdim=True)
        q = torch.sigmoid(lq)

        v0, H0 = eval_jensen_padded_L1_and_H(nu0, m)
        v1, H1 = eval_jensen_padded_L1_and_H(nu1, m)
        C01 = eval_C_pair(nu0, nu1, m)
        # Require non-trivial entropy (at least one has H >= 0.05) AND C01 <= min(H0, H1)
        v_root = C01 - torch.minimum(H0, H1)
        v_nontriv = 0.05 - torch.maximum(H0, H1)
        viol = torch.maximum(torch.maximum(v0, v1), torch.maximum(v_root, v_nontriv))

        p0 = nu0 @ bmat; p1 = nu1 @ bmat
        pm = (1 - q[:, None]) * p0 + q[:, None] * p1
        mp_suf = pm.max(dim=1).values
        mp_full = torch.maximum(q, mp_suf)
        pen = 10.0 if step < 250 else (50.0 if step < 550 else 250.0)
        obj = torch.where(torch.arange(B) < B // 2, mp_suf, mp_full)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0) + 0.5 * pen * torch.clamp(viol, min=0.0)**2).sum()
        loss.backward(); opt.step()
        if step == 550:
            for g in opt.param_groups: g['lr'] = 0.01
        elif step == 750:
            for g in opt.param_groups: g['lr'] = 0.002
        if step % 25 == 0 or step == 899:
            with torch.no_grad():
                feas = viol <= 1e-5
                if feas.any():
                    fs = torch.where(feas, mp_suf, torch.full_like(mp_suf, 9.0))
                    bi = int(torch.argmin(fs).item())
                    if fs[bi].item() < best_suf:
                        best_suf = fs[bi].item()
                        w_suf = (nu0[bi].clone(), nu1[bi].clone(), q[bi].item(), C01[bi].item(), H0[bi].item(), H1[bi].item(), viol[bi].item())
                    ff = torch.where(feas, mp_full, torch.full_like(mp_full, 9.0))
                    bj = int(torch.argmin(ff).item())
                    if ff[bj].item() < best_full:
                        best_full = ff[bj].item()
    print(f"  m={m}: BEST suffix max_p = {best_suf:.6f} | BEST full max(q, p_mix) = {best_full:.6f}", flush=True)
    if w_suf is not None and best_suf < 0.502:
        nu0, nu1, q, C01, H0, H1, vl = w_suf
        print(f"    q={q:.5f}, C={C01:.5f}, H0={H0:.5f}, H1={H1:.5f}, viol={vl:.2e}")
        print(f"    p0={np.round((nu0@bmat).numpy(),4)}, p1={np.round((nu1@bmat).numpy(),4)}, pm={np.round(((1-q)*(nu0@bmat)+q*(nu1@bmat)).numpy(),4)}")
        if best_suf < 0.499:
            print(f"    nu0={[(bin(u)[2:].zfill(m), round(nu0[u].item(),4)) for u in range(N) if nu0[u]>1e-4]}")
            print(f"    nu1={[(bin(u)[2:].zfill(m), round(nu1[u].item(),4)) for u in range(N) if nu1[u]>1e-4]}")

print("\n=== 2. 4-LEAF (depth-2 prefix + M=100 copies of nu_{00..11} in J_3) ATTACK ===", flush=True)
# Exact (Jensen-Padded-L1) on a 4-leaf tree: 2-bit prefix with weights w = (w00, w01, w10, w11) and 4 leaves nu_0..nu_3 in J_3, repeated M=100 times!
m = 3; N = 8; M = 100.0
idx = torch.arange(N)
bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
B = 256
torch.manual_seed(909); rng = np.random.default_rng(909)
# Masks for 4 leaves:
lm = np.ones((B, 4, N), dtype=np.float64)
for b in range(B // 3, B):
    for j in range(4):
        p = (rng.random(N) < rng.uniform(0.35, 0.85)).astype(np.float64)
        if p.sum() < 2: p[0] = p[-1] = 1.0
        lm[b, j] = p
# Put our exact (nu1, nu2, nu3, nu3) seed in b=0..15!
for b in range(16):
    lm[b, 0] = [1,0,0,0,1,0,0,1]
    lm[b, 1] = [1,0,1,0,0,0,0,1]
    lm[b, 2] = [1,1,0,0,0,0,0,1]
    lm[b, 3] = [1,1,1,1,1,1,1,1]
lm_t = torch.tensor(lm)
ll = (torch.randn((B, 4, N), dtype=torch.float64) * 1.5).requires_grad_(True)
lw = (torch.randn((B, 4), dtype=torch.float64) * 1.0).requires_grad_(True)
opt = torch.optim.Adam([ll, lw], lr=0.04)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

best_4l = 9.0; w_4l = None
for step in range(900):
    opt.zero_grad()
    el = torch.exp(ll - ll.max(dim=2, keepdim=True).values) * lm_t
    nus = el / el.sum(dim=2, keepdim=True) # (B, 4, 8)
    w = torch.softmax(lw, dim=1) # (B, 4)

    # Leaf J_3 constraints & entropies
    v_leaf = torch.full((B,), -1e9, dtype=torch.float64)
    Hs = []
    for j in range(4):
        vj, Hj = eval_jensen_padded_L1_and_H(nus[:, j, :], m)
        v_leaf = torch.maximum(v_leaf, vj)
        Hs.append(Hj)
    Hs = torch.stack(Hs, dim=1) # (B, 4)
    # Pairwise C_{ij} for i,j in 0..3
    Cmat = torch.zeros((B, 4, 4), dtype=torch.float64)
    for i in range(4):
        for j in range(4):
            Cmat[:, i, j] = eval_C_pair(nus[:, i, :], nus[:, j, :], m)

    # Prefix node 0 (branch 00 vs 01):
    m00, m01, m10, m11 = w[:, 0], w[:, 1], w[:, 2], w[:, 3]
    m0 = m00 + m01; m1 = m10 + m11
    q0 = m01 / torch.clamp(m0, min=1e-15)
    q1 = m11 / torch.clamp(m1, min=1e-15)
    qr = m1
    # Scaled by M on leaves:
    # Node 0: C0 = M * Cmat[:, 0, 1], H(00) = M*Hs[:,0], H(01) = M*Hs[:,1]
    lr0 = torch.log2(torch.clamp(m01, min=1e-30) / torch.clamp(m00, min=1e-30))
    v0A = M * (Cmat[:, 0, 1] - Hs[:, 1])
    v0B = M * (Cmat[:, 0, 1] - Hs[:, 0]) - lr0
    # Node 1: C1 = M * Cmat[:, 2, 3]
    lr1 = torch.log2(torch.clamp(m11, min=1e-30) / torch.clamp(m10, min=1e-30))
    v1A = M * (Cmat[:, 2, 3] - Hs[:, 3])
    v1B = M * (Cmat[:, 2, 3] - Hs[:, 2]) - lr1
    # Root node:
    # H(mu_0) = h(q0) + (1-q0)*M*H00 + q0*M*H01
    # H(mu_1) = h(q1) + (1-q1)*M*H10 + q1*M*H11
    # C(mu_0, mu_1) = h(max(q0, q1)) + M * [ (1-max)*C02 + (q1-q0)_+*C03 + (q0-q1)_+*C12 + min*C13 ]
    H_r0 = h_t(q0) + (1 - q0) * M * Hs[:, 0] + q0 * M * Hs[:, 1]
    H_r1 = h_t(q1) + (1 - q1) * M * Hs[:, 2] + q1 * M * Hs[:, 3]
    mx = torch.maximum(q0, q1); mn = torch.minimum(q0, q1)
    C_r = h_t(mx) + M * ((1 - mx) * Cmat[:, 0, 2]
                         + torch.clamp(q1 - q0, min=0.0) * Cmat[:, 0, 3]
                         + torch.clamp(q0 - q1, min=0.0) * Cmat[:, 1, 2]
                         + mn * Cmat[:, 1, 3])
    lrr = torch.log2(torch.clamp(m1, min=1e-30) / torch.clamp(m0, min=1e-30))
    vrA = C_r - H_r1
    vrB = C_r - H_r0 - lrr

    # Note: divide prefix violations by M ONLY for scaling gradient, check UNDIVIDED for feasibility!
    v_pref_raw = torch.stack([v0A, v0B, v1A, v1B, vrA, vrB], dim=1).max(dim=1).values
    viol_raw = torch.maximum(v_leaf, v_pref_raw)
    viol_scaled = torch.maximum(v_leaf, v_pref_raw / M)

    p_pref1 = m1
    p_pref2 = m01 + m11
    p_leaves = torch.einsum('bj,bjn,nk->bk', w, nus, bmat) # (B, 3)
    all_p = torch.cat([p_pref1[:, None], p_pref2[:, None], p_leaves], dim=1)
    mp = all_p.max(dim=1).values

    pen = 10.0 if step < 250 else (60.0 if step < 550 else 300.0)
    loss = (mp + pen * torch.clamp(viol_scaled + 1e-6, min=0.0) + 0.5 * pen * torch.clamp(viol_scaled, min=0.0)**2).sum()
    loss.backward(); opt.step()
    if step == 550:
        for g in opt.param_groups: g['lr'] = 0.01
    elif step == 750:
        for g in opt.param_groups: g['lr'] = 0.002
    if step % 25 == 0 or step == 899:
        with torch.no_grad():
            feas = viol_raw <= 1e-4
            if feas.any():
                ff = torch.where(feas, mp, torch.full_like(mp, 9.0))
                bi = int(torch.argmin(ff).item())
                if ff[bi].item() < best_4l:
                    best_4l = ff[bi].item()
                    w_4l = (w[bi].clone(), all_p[bi].clone(), Hs[bi].clone(), viol_raw[bi].item())

print(f"  4-leaf (d=2, m=3, M=100 UNDIVIDED): BEST feasible max_p = {best_4l:.6f}", flush=True)
if w_4l is not None:
    ww, ap, HH, vr = w_4l
    print(f"    w={np.round(ww.numpy(),4)}, all_p={np.round(ap.numpy(),5)}, Hs={np.round(HH.numpy(),4)}, viol_raw={vr:.2e}")
