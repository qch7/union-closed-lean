import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

def make_y_grid(grid_pts=25):
    ys = torch.linspace(0.0, 1.0, grid_pts, dtype=torch.float64)
    extra = torch.tensor([1e-5, 1e-4, 1e-3, 5e-3, 0.02, 0.05], dtype=torch.float64)
    return torch.sort(torch.cat([ys, extra])).values

YS = make_y_grid(25)

def compute_M_ind_pair(mu_A, mask_B, m):
    """
    Exact bottom-up DP for sup_{supp(nu) subset mask_B} I(mu_A, nu)
    mu_A: (B, 2^m) normalized distribution
    mask_B: (B, 2^m) boolean support mask (at least one True per row if active)
    Returns (B,) value.
    """
    B = mu_A.shape[0]
    G = YS.shape[0]
    ms = [None] * (m + 1); ms[m] = mu_A
    bs = [None] * (m + 1); bs[m] = mask_B
    for k in range(m - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
        bs[k] = bs[k + 1].view(B, 1 << k, 2).any(dim=2)

    V = torch.zeros((B, 1 << m), dtype=torch.float64)
    for k in range(m - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        u_prob = q.unsqueeze(2) + YS.view(1, 1, G) * (1.0 - q.unsqueeze(2))
        phi = (mk.unsqueeze(2) * h_t(u_prob)).sum(dim=1) # (B, G)

        V2 = V.view(B, K, 2)
        V0 = V2[:, :, 0]; V1 = V2[:, :, 1]
        b2 = bs[k + 1].view(B, K, 2)
        has0 = b2[:, :, 0]; has1 = b2[:, :, 1]
        cand = phi.unsqueeze(1) + (1.0 - YS).view(1, 1, G) * V0.unsqueeze(2) + YS.view(1, 1, G) * V1.unsqueeze(2)
        V_both = cand.max(dim=2).values
        V_only0 = phi[:, 0:1] + V0
        V_only1 = phi[:, -1:] + V1
        V = torch.where(has0 & has1, V_both, torch.where(has0, V_only0, torch.where(has1, V_only1, torch.zeros_like(V0))))
    return V[:, 0]

def compute_entropies(mu, n):
    # Returns list H_lvl[k] of shape (B, 2^k), and ms[k] of shape (B, 2^k)
    B = mu.shape[0]
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    H_lvl = [None] * (n + 1)
    H_lvl[n] = torch.zeros((B, 1 << n), dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H2 = H_lvl[k + 1].view(B, K, 2)
        H_lvl[k] = h_t(q) + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
    return ms, H_lvl

def max_violation(mu, n, mode="subtree"):
    """
    mode:
      - 'global': M_ind(mu) <= H(mu)
      - 'subtree': M_ind(mu_u) <= H(mu_u) for all active u
      - 'cross': subtree + M_ind(mu_{u0}, supp(mu_{u1})) <= min(H(mu_{u1}), H(mu_{u0}) + log2(q/(1-q)))
                 + M_ind(mu_{u1}, supp(mu_{u0})) <= min(H(mu_{u1}), H(mu_{u0}) + log2(q/(1-q)))
    """
    B = mu.shape[0]
    ms, H_lvl = compute_entropies(mu, n)
    viols = [0.05 - H_lvl[0][:, 0]]
    mask_full = mu > 1e-8

    if mode == "global":
        M0 = compute_M_ind_pair(mu, mask_full, n)
        viols.append(M0 - H_lvl[0][:, 0])
        return torch.stack(viols, dim=1).max(dim=1).values, H_lvl[0][:, 0]

    # For every level k = 0..n-1 and every prefix u in 0..2^k-1:
    for k in range(n):
        m = n - k
        K = 1 << k
        sub_sz = 1 << m
        mu_sub = mu.view(B, K, sub_sz) # unnormalized
        mk = ms[k] # (B, K)
        active = mk > 1e-7
        mu_norm = mu_sub / torch.where(active, mk, torch.ones_like(mk)).unsqueeze(2)
        mask_sub = mu_sub > 1e-8
        # Flatten (B*K, sub_sz)
        M_self = compute_M_ind_pair(mu_norm.reshape(B * K, sub_sz), mask_sub.reshape(B * K, sub_sz), m).view(B, K)
        v_self = torch.where(active, M_self - H_lvl[k], torch.full_like(M_self, -10.0))
        viols.append(v_self.max(dim=1).values)

        if mode == "cross" and m >= 2:
            half = 1 << (m - 1)
            mu_sub2 = mu_sub.view(B, K, 2, half)
            m0 = ms[k + 1].view(B, K, 2)[:, :, 0]
            m1 = ms[k + 1].view(B, K, 2)[:, :, 1]
            both = (m0 > 1e-7) & (m1 > 1e-7)
            mu0 = mu_sub2[:, :, 0, :] / torch.where(m0 > 1e-7, m0, torch.ones_like(m0)).unsqueeze(2)
            mu1 = mu_sub2[:, :, 1, :] / torch.where(m1 > 1e-7, m1, torch.ones_like(m1)).unsqueeze(2)
            mask0 = mu_sub2[:, :, 0, :] > 1e-8
            mask1 = mu_sub2[:, :, 1, :] > 1e-8
            M01 = compute_M_ind_pair(mu0.reshape(B * K, half), mask1.reshape(B * K, half), m - 1).view(B, K)
            M10 = compute_M_ind_pair(mu1.reshape(B * K, half), mask0.reshape(B * K, half), m - 1).view(B, K)
            H0 = H_lvl[k + 1].view(B, K, 2)[:, :, 0]
            H1 = H_lvl[k + 1].view(B, K, 2)[:, :, 1]
            q = torch.where(both, m1 / (m0 + m1), torch.full_like(m0, 0.5))
            log_ratio = torch.log2(torch.clamp(q, 1e-9, 1.0 - 1e-9) / torch.clamp(1.0 - q, 1e-9, 1.0 - 1e-9))
            rhs = torch.minimum(H1, H0 + log_ratio)
            v01 = torch.where(both, M01 - rhs, torch.full_like(M01, -10.0))
            v10 = torch.where(both, M10 - rhs, torch.full_like(M10, -10.0))
            viols.append(v01.max(dim=1).values)
            viols.append(v10.max(dim=1).values)

    return torch.stack(viols, dim=1).max(dim=1).values, H_lvl[0][:, 0]

def run_exp(n, mode, force_empty=False, B=256, steps=600, seed=42):
    torch.manual_seed(seed)
    N = 1 << n
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    masks = (torch.rand((B, N)) < 0.55).to(torch.float64)
    masks[:B//3] = 1.0
    for i in range(B):
        if force_empty: masks[i, 0] = 1.0
        if masks[i].sum() < 2: masks[i, 0] = 1.0; masks[i, N-1] = 1.0
    logits = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)
    best = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
        mu = ex / ex.sum(dim=1, keepdim=True)
        viol, H_val = max_violation(mu, n, mode=mode)
        p = mu @ bmat
        obj = p.max(dim=1).values
        pen = 15.0 if step < 200 else (80.0 if step < 400 else 300.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 30 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (p[bi].numpy().copy(), H_val[bi].item(), viol[bi].item(), mu[bi].numpy().copy())
    print(f"[n={n}, mode={mode:7s}, empty={str(force_empty):5s}] MIN max_p = {best:.6f}", flush=True)
    if wit is not None:
        p0, h0, v0, mu0 = wit
        supp = [(bin(u)[2:].zfill(n), round(mu0[u], 4)) for u in range(N) if mu0[u] > 1e-3]
        print(f"   p={np.round(p0, 5)} | H={h0:.5f}, viol={v0:.2e} | supp={supp[:8]}", flush=True)

for n in [2, 3, 4]:
    run_exp(n, "global", force_empty=True, B=256, steps=500, seed=10+n)
    run_exp(n, "subtree", force_empty=False, B=256, steps=500, seed=20+n)
    run_exp(n, "cross", force_empty=False, B=256, steps=500, seed=30+n)
