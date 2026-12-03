import math, numpy as np, torch

torch.set_num_threads(4)

def eval_J_full(mu, n):
    """Return (max_viol_AB, H_total, S_total, p_vec, H_vec) for batch (B, 2^n)."""
    B = mu.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    max_v = torch.full((B,), -1e9, dtype=torch.float64)
    H_vec = [None] * n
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
        H_vec[k] = (mk * hq).sum(dim=1)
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
    H_vec = torch.stack(H_vec, dim=1) # (B, n)
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    p_vec = mu @ bmat # (B, n)
    S = (p_vec * H_vec).sum(dim=1)
    return max_v, H[:, 0], S, p_vec, H_vec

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

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

print("=== 1. MIN S(mu)/H(mu) OVER J_n (ARBITRARY FIXED ORDER, n = 2, 3, 4, 5) ===", flush=True)
for n in [2, 3, 4, 5]:
    N = 1 << n; B = 256
    torch.manual_seed(10 + n); rng = np.random.default_rng(10 + n)
    masks = np.ones((B, N))
    for b in range(B // 3, B):
        m = (rng.random(N) < rng.uniform(0.25, 0.85)).astype(np.float64)
        if m.sum() < 2: m[0] = m[-1] = 1.0
        masks[b] = m
    mt = torch.tensor(masks)
    logits = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.04)
    best_r = 9.0; best_p = None
    for step in range(600):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * mt
        mu = ex / ex.sum(dim=1, keepdim=True)
        viol, H, S, p_vec, _ = eval_J_full(mu, n)
        ratio = S / torch.clamp(H, min=0.05)
        v_all = torch.maximum(viol, 0.05 - H)
        pen = 15.0 if step < 250 else 150.0
        loss = (ratio + pen * torch.clamp(v_all + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == 599:
            with torch.no_grad():
                f = v_all <= 1e-5
                if f.any():
                    fr = torch.where(f, ratio, torch.full_like(ratio, 9.0))
                    bi = int(torch.argmin(fr).item())
                    if fr[bi].item() < best_r:
                        best_r = fr[bi].item(); best_p = p_vec[bi].numpy().copy()
    print(f"  n={n}: MIN S(mu)/H(mu) over J_{n} = {best_r:.6f} | p={np.round(best_p, 4)}", flush=True)

print("\n=== 2. MIN 1-STEP c_ind AND MIN K/(H0+H1) OVER J_m PAIRS (m = 2, 3, 4) ===", flush=True)
for m in [2, 3, 4]:
    N = 1 << m; B = 384
    torch.manual_seed(60 + m); rng = np.random.default_rng(60 + m)
    m0 = np.ones((B, N)); m1 = np.ones((B, N))
    for b in range(B // 3, B):
        p0 = (rng.random(N) < rng.uniform(0.25, 0.85)).astype(np.float64)
        p1 = (rng.random(N) < rng.uniform(0.25, 0.85)).astype(np.float64)
        if p0.sum() < 1: p0[0] = 1.0
        if p1.sum() < 1: p1[-1] = 1.0
        m0[b] = p0; m1[b] = p1
    m0_t = torch.tensor(m0); m1_t = torch.tensor(m1)
    l0 = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    l1 = (torch.randn((B, N), dtype=torch.float64)*1.5).requires_grad_(True)
    lq = (torch.randn(B, dtype=torch.float64)*1.0).requires_grad_(True)
    opt = torch.optim.Adam([l0, l1, lq], lr=0.04)

    best_cind = 9.0; best_KH = 9.0; w_cind = None; w_KH = None
    for step in range(700):
        opt.zero_grad()
        e0 = torch.exp(l0 - l0.max(dim=1, keepdim=True).values) * m0_t
        mu0 = e0 / e0.sum(dim=1, keepdim=True)
        e1 = torch.exp(l1 - l1.max(dim=1, keepdim=True).values) * m1_t
        mu1 = e1 / e1.sum(dim=1, keepdim=True)
        q = 0.01 + 0.98 * torch.sigmoid(lq)

        v0, H0, S0, p0, Hv0 = eval_J_full(mu0, m)
        v1, H1, S1, p1, Hv1 = eval_J_full(mu1, m)
        C01 = eval_C_pair(mu0, mu1, m)
        lr = torch.log2(q / (1.0 - q))
        vA = C01 - H1
        vB = C01 - H0 - lr
        K = (p1 * Hv0 + p0 * Hv1).sum(dim=1)
        hq = h_t(q)
        cind = (q * hq + q * (1 - q) * K) / (hq + q * (1 - q) * (H0 + H1))
        rKH = K / torch.clamp(H0 + H1, min=0.05)

        # First half minimizes c_ind (subject to v0, v1, vA, vB), second half minimizes K/(H0+H1) (subject to v0, v1, C01 <= min(H0, H1))!
        v_first = torch.maximum(torch.maximum(v0, v1), torch.maximum(vA, vB))
        v_second = torch.maximum(torch.maximum(v0, v1), torch.maximum(C01 - torch.minimum(H0, H1), 0.05 - (H0 + H1)))
        viol = torch.where(torch.arange(B) < B // 2, v_first, v_second)
        obj = torch.where(torch.arange(B) < B // 2, cind, rKH)

        pen = 15.0 if step < 250 else (80.0 if step < 500 else 300.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == 699:
            with torch.no_grad():
                f1 = v_first[:B//2] <= 1e-5
                if f1.any():
                    c1 = torch.where(f1, cind[:B//2], torch.full_like(cind[:B//2], 9.0))
                    bi = int(torch.argmin(c1).item())
                    if c1[bi].item() < best_cind:
                        best_cind = c1[bi].item()
                        w_cind = (q[bi].item(), H0[bi].item(), H1[bi].item(), K[bi].item(), p0[bi].numpy().copy(), p1[bi].numpy().copy())
                f2 = v_second[B//2:] <= 1e-5
                if f2.any():
                    k2 = torch.where(f2, rKH[B//2:], torch.full_like(rKH[B//2:], 9.0))
                    bj = int(torch.argmin(k2).item()) + B // 2
                    if rKH[bj].item() < best_KH:
                        best_KH = rKH[bj].item()
                        w_KH = (H0[bj].item(), H1[bj].item(), K[bj].item(), p0[bj].numpy().copy(), p1[bj].numpy().copy())
    print(f"  m={m}: MIN 1-step c_ind = {best_cind:.6f} | MIN K/(H0+H1) [C<=min(H0,H1)] = {best_KH:.6f}", flush=True)
    if w_cind:
        qq, h0, h1, kk, pp0, pp1 = w_cind
        print(f"    worst c_ind: q={qq:.4f}, H0={h0:.4f}, H1={h1:.4f}, K={kk:.4f}, p0={np.round(pp0,3)}, p1={np.round(pp1,3)}")
    if w_KH:
        h0, h1, kk, pp0, pp1 = w_KH
        print(f"    worst K/(H0+H1): H0={h0:.4f}, H1={h1:.4f}, K={kk:.4f}, p0={np.round(pp0,3)}, p1={np.round(pp1,3)}")
