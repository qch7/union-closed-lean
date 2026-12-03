import math, numpy as np, torch

torch.set_num_threads(4)

def h_s(x):
    if x <= 1e-15 or x >= 1-1e-15: return 0.0
    return -x*math.log2(x) - (1-x)*math.log2(1-x)

# 1. Compute exact beta_min(c) and beta_max(c) for c in [0.38, 0.445]
print("=== 1. Exact feasible [beta_min(c), beta_max(c)] for 1-step S >= c*H induction ===")
qs_lo = np.linspace(1e-5, 0.4999, 5000)
qs_hi = np.linspace(0.5001, 1.0 - 1e-5, 5000)
for c in [0.385, 0.390, 0.400, 0.410, 0.420, 0.430, 0.440, 0.44038]:
    q_sub = qs_lo[qs_lo < c]
    vals_lo = [(c - q)*h_s(q) / (q*(1-q)*math.log2((1-q)/q)) for q in q_sub]
    bmin = max(vals_lo)
    vals_hi = [(q - c)*h_s(q) / (q*(1-q)*math.log2(q/(1-q))) for q in qs_hi]
    bmax = min(vals_hi)
    print(f"  c = {c:.5f}: beta_min = {bmin:.6f}, beta_max = {bmax:.6f} (1-c = {1-c:.6f}) | feasible={bmin <= bmax}")

# 2. Test MCI(c, beta): K(mu0, mu1) >= (c + beta)*H0 + c*H1 - beta*C(mu0, mu1)
#    on continuous J_m pairs (mu0, mu1 in J_m, C(mu0, mu1) <= H1) for m = 2, 3, 4!
#    Equivalently, for fixed beta, find MIN over (mu0, mu1 in J_m, C<=H1) of:
#      c_val(beta) = (K + beta*(C - H0)) / (H0 + H1) !!
def eval_J_full(mu, n):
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
    H_vec = torch.stack(H_vec, dim=1)
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    p_vec = mu @ bmat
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

print("\n=== 2. MIN (K + beta*(C - H0)) / (H0 + H1) over ALL (mu0, mu1 in J_m, C <= H1) at beta = 0.47 (target c = 0.40!) ===", flush=True)
beta = 0.47
for m in [2, 3, 4]:
    N = 1 << m; B = 384
    torch.manual_seed(80 + m); rng = np.random.default_rng(80 + m)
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
    opt = torch.optim.Adam([l0, l1], lr=0.04)
    best_c = 9.0; best_info = None
    for step in range(700):
        opt.zero_grad()
        e0 = torch.exp(l0 - l0.max(dim=1, keepdim=True).values) * m0_t
        mu0 = e0 / e0.sum(dim=1, keepdim=True)
        e1 = torch.exp(l1 - l1.max(dim=1, keepdim=True).values) * m1_t
        mu1 = e1 / e1.sum(dim=1, keepdim=True)
        v0, H0, S0, p0, Hv0 = eval_J_full(mu0, m)
        v1, H1, S1, p1, Hv1 = eval_J_full(mu1, m)
        C01 = eval_C_pair(mu0, mu1, m)
        K = (p1 * Hv0 + p0 * Hv1).sum(dim=1)
        c_val = (K + beta * (C01 - H0)) / torch.clamp(H0 + H1, min=0.05)
        viol = torch.maximum(torch.maximum(v0, v1), torch.maximum(C01 - H1, 0.05 - (H0 + H1)))
        pen = 15.0 if step < 250 else (80.0 if step < 500 else 300.0)
        loss = (c_val + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == 699:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    cc = torch.where(f, c_val, torch.full_like(c_val, 9.0))
                    bi = int(torch.argmin(cc).item())
                    if cc[bi].item() < best_c:
                        best_c = cc[bi].item()
                        best_info = (H0[bi].item(), H1[bi].item(), C01[bi].item(), K[bi].item(), p0[bi].numpy().copy(), p1[bi].numpy().copy())
    print(f"  m={m} (beta={beta}): MIN c_val = {best_c:.6f}", flush=True)
    if best_info:
        h0, h1, c01, kk, pp0, pp1 = best_info
        print(f"    H0={h0:.4f}, H1={h1:.4f}, C={c01:.4f}, K={kk:.4f}, p0={np.round(pp0,3)}, p1={np.round(pp1,3)}")
