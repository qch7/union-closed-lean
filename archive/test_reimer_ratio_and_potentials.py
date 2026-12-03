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

print("=== CHECK A: MIN Delta(mu1) / (H(mu0) - C(mu0, mu1)) over mu0, mu1 in J_m ===", flush=True)
for m in [2, 3, 4]:
    N = 1 << m; B = 256
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    torch.manual_seed(50 + m); rng = np.random.default_rng(50 + m)
    m0_m = np.ones((B, N)); m1_m = np.ones((B, N))
    for b in range(B // 3, B):
        p0 = (rng.random(N) < rng.uniform(0.3, 0.85)).astype(np.float64)
        p1 = (rng.random(N) < rng.uniform(0.3, 0.85)).astype(np.float64)
        if p0.sum() < 2: p0[0] = p0[-1] = 1.0
        if p1.sum() < 1: p1[-1] = 1.0
        m0_m[b] = p0; m1_m[b] = p1
    m0_t = torch.tensor(m0_m); m1_t = torch.tensor(m1_m)
    l0 = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    l1 = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    opt = torch.optim.Adam([l0, l1], lr=0.04)

    best_r = 99.0; best_r_noA = 99.0; best_info = None
    for step in range(700):
        opt.zero_grad()
        e0 = torch.exp(l0 - l0.max(dim=1, keepdim=True).values) * m0_t
        mu0 = e0 / e0.sum(dim=1, keepdim=True)
        e1 = torch.exp(l1 - l1.max(dim=1, keepdim=True).values) * m1_t
        mu1 = e1 / e1.sum(dim=1, keepdim=True)
        v0, H0 = eval_jensen_padded_L1_and_H(mu0, m)
        v1, H1 = eval_jensen_padded_L1_and_H(mu1, m)
        C01 = eval_C_pair(mu0, mu1, m)
        gap = H0 - C01
        Delta1 = (mu1 @ bmat).sum(dim=1) - 0.5 * H1
        ratio = Delta1 / torch.clamp(gap, min=0.05)
        # First half requires C01 <= H1 (with A), second half does NOT require C01 <= H1!
        v_A = torch.where(torch.arange(B) < B // 2, C01 - H1, torch.full_like(C01, -1.0))
        viol = torch.maximum(torch.maximum(v0, v1), torch.maximum(v_A, 0.05 - gap))
        pen = 15.0 if step < 250 else (80.0 if step < 500 else 300.0)
        loss = (ratio + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == 699:
            with torch.no_grad():
                f1 = (viol[:B//2] <= 1e-5)
                if f1.any():
                    r1 = torch.where(f1, ratio[:B//2], torch.full_like(ratio[:B//2], 99.0))
                    bi = int(torch.argmin(r1).item())
                    if r1[bi].item() < best_r:
                        best_r = r1[bi].item()
                        best_info = (Delta1[bi].item(), gap[bi].item(), H0[bi].item(), H1[bi].item(), C01[bi].item(), (mu1[bi]@bmat).numpy())
                f2 = (viol[B//2:] <= 1e-5)
                if f2.any():
                    r2 = torch.where(f2, ratio[B//2:], torch.full_like(ratio[B//2:], 99.0))
                    bj = int(torch.argmin(r2).item())
                    if r2[bj].item() < best_r_noA:
                        best_r_noA = r2[bj].item()
    print(f"  m={m}: MIN Delta(mu1)/(H0-C) [WITH C<=H1] = {best_r:.6f} | [WITHOUT C<=H1] = {best_r_noA:.6f}", flush=True)
    if best_info:
        D1, g, h0, h1, c01, p1 = best_info
        print(f"    Delta1={D1:.4f}, H0-C={g:.4f}, H0={h0:.4f}, H1={h1:.4f}, C={c01:.4f}, p1={np.round(p1,4)}")

# CHECK B: Does Delta(mu1) >= H(mu0) - C(mu0, mu1) ACTUALLY HOLD EVEN WITHOUT mu0 in J_m?!
# WAIT A SECOND!! CHECK IF Delta(mu1) >= H(mu0) - C(mu0, mu1) HOLDS FOR *ANY* mu0 (arbitrary distribution!) AND ANY mu1 in J_m!!
print("\n=== CHECK B: MIN Delta(mu1) / (H(mu0) - C(mu0, mu1)) for ARBITRARY mu0 and mu1 in J_m ===", flush=True)
for m in [2, 3]:
    N = 1 << m; B = 256
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    torch.manual_seed(90 + m)
    l0 = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    l1 = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    opt = torch.optim.Adam([l0, l1], lr=0.04)
    best_r = 99.0
    for step in range(600):
        opt.zero_grad()
        mu0 = torch.softmax(l0, dim=1)
        mu1 = torch.softmax(l1, dim=1)
        H0 = -torch.sum(mu0 * torch.log2(torch.clamp(mu0, min=1e-30)), dim=1)
        v1, H1 = eval_jensen_padded_L1_and_H(mu1, m)
        C01 = eval_C_pair(mu0, mu1, m)
        gap = H0 - C01
        Delta1 = (mu1 @ bmat).sum(dim=1) - 0.5 * H1
        ratio = Delta1 / torch.clamp(gap, min=0.05)
        viol = torch.maximum(v1, 0.05 - gap)
        pen = 15.0 if step < 250 else 150.0
        loss = (ratio + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == 599:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    rr = torch.where(f, ratio, torch.full_like(ratio, 99.0))
                    mn_v = rr.min().item()
                    if mn_v < best_r: best_r = mn_v
    print(f"  m={m} (ARBITRARY mu0, mu1 in J_{m}): MIN Delta(mu1)/(H0-C) = {best_r:.6f}", flush=True)
