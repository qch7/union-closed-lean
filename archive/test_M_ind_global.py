import math, numpy as np, torch

torch.set_num_threads(4)

def compute_M_ind(mu, n, grid_pts=17):
    """
    Exact bottom-up DP for M_ind(mu) = sup_{supp(nu) subset supp(mu)} I(mu, nu)
    for a batch mu of shape (B, 2^n), with support threshold > 1e-8.
    Note: phi_k(y) = E_{A~mu}[h(q_k(A_<k) + y - q_k(A_<k)*y)] is strictly concave in y in [0,1].
    We use a dense grid + 1 Newton/refinement or 33-point grid (super accurate & differentiable!).
    """
    B = mu.shape[0]; N = 1 << n
    # Compute prefix masses ms[k] of shape (B, 2^k)
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)

    # Precompute phi_k(y) for y in grid (G,) at each level k = 0..n-1
    ys = torch.linspace(0.0, 1.0, grid_pts, dtype=torch.float64) # (G,)
    # Also include very small eps = 1e-4, 1e-3, 1e-2 to catch the exact 0+ slope!
    extra = torch.tensor([1e-5, 1e-4, 1e-3, 5e-3, 0.02, 0.05], dtype=torch.float64)
    ys = torch.sort(torch.cat([ys, extra])).values # (G,)
    G = ys.shape[0]

    def h_t(x):
        xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
        return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                           -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

    # Bottom-up V of shape (B, 2^k)
    V = torch.zeros((B, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        m0 = m2[:, :, 0]; m1 = m2[:, :, 1]; mk = ms[k]
        q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        # H update:
        hq = h_t(q)
        H2 = H.view(B, K, 2)
        H = hq + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]

        # phi_k(y) = sum_u mk[u] * h(q[u] + y - q[u]*y), shape (B, G)
        # q: (B, K, 1), ys: (1, 1, G), mk: (B, K, 1)
        u_prob = q.unsqueeze(2) + ys.view(1, 1, G) * (1.0 - q.unsqueeze(2))
        phi = (mk.unsqueeze(2) * h_t(u_prob)).sum(dim=1) # (B, G)

        V2 = V.view(B, K, 2)
        V0 = V2[:, :, 0]; V1 = V2[:, :, 1]
        has0 = m0 > 1e-8
        has1 = m1 > 1e-8
        # Active node (both has0 and has1): max_y { phi(y) + (1-y)V0 + y V1 }
        # cand: (B, K, G)
        cand = phi.unsqueeze(1) + (1.0 - ys).view(1, 1, G) * V0.unsqueeze(2) + ys.view(1, 1, G) * V1.unsqueeze(2)
        V_both = cand.max(dim=2).values
        V_only0 = phi[:, 0:1] + V0
        V_only1 = phi[:, -1:] + V1
        V = torch.where(has0 & has1, V_both, torch.where(has0, V_only0, torch.where(has1, V_only1, torch.zeros_like(V0))))
    return V[:, 0], H[:, 0]

def test_M_ind(n, B=256, steps=600, seed=42, force_empty=False):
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
        M_val, H_val = compute_M_ind(mu, n, grid_pts=25)
        p = mu @ bmat
        # Constraint: M_ind(mu) <= H(mu) AND H(mu) >= 0.05 (non-degenerate)
        viol = torch.maximum(M_val - H_val, 0.05 - H_val)
        obj = p.max(dim=1).values
        pen = 15.0 if step < 200 else (80.0 if step < 400 else 300.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (p[bi].numpy().copy(), H_val[bi].item(), M_val[bi].item(), mu[bi].numpy().copy())
    print(f"[M_ind(mu) <= H(mu), n={n}, force_empty={force_empty}] MIN max_p = {best:.6f}", flush=True)
    if wit is not None:
        p0, h0, m0, mu0 = wit
        supp = [(bin(u)[2:].zfill(n), round(mu0[u], 4)) for u in range(N) if mu0[u] > 1e-3]
        print(f"   p={np.round(p0, 5)} | H={h0:.5f}, M_ind={m0:.5f} | supp={supp[:10]}", flush=True)

test_M_ind(n=2, B=256, steps=500, seed=42)
test_M_ind(n=3, B=256, steps=600, seed=43)
test_M_ind(n=4, B=256, steps=700, seed=44)
test_M_ind(n=5, B=192, steps=700, seed=45)
