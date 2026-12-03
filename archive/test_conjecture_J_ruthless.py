import math, numpy as np, torch

torch.set_num_threads(4)

def eval_jensen_padded_L1(mu, n):
    """
    EXACT (Jensen-Padded-L1) violations in a single fixed coordinate order 1..n.
    At every active node (k, u) with m_{u0} > eps and m_{u1} > eps:
      (A) C(mu_{u0}, mu_{u1}) <= H(mu_{u1})
      (B) C(mu_{u0}, mu_{u1}) <= H(mu_{u0}) + log2(q_k(u) / (1 - q_k(u)))
    Returns: (max_viol_AB, max_viol_A, max_viol_B) of shape (B,)
    """
    B = mu.shape[0]
    N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
    ms = [None] * (n + 1)
    ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)

    max_vA = torch.full((B,), -1e9, dtype=torch.float64)
    max_vB = torch.full((B,), -1e9, dtype=torch.float64)

    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        m0 = m2[:, :, 0]
        m1 = m2[:, :, 1]
        mk = ms[k]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2 * K, 2)
        idx1 = torch.arange(1, 2 * K, 2)
        C01 = C[:, idx0, idx1]
        H0 = H[:, idx0]
        H1 = H[:, idx1]
        log_ratio = torch.log2(torch.clamp(m1, min=1e-30) / torch.clamp(m0, min=1e-30))

        vA_k = torch.where(active, C01 - H1, torch.full_like(C01, -1e9))
        vB_k = torch.where(active, C01 - H0 - log_ratio, torch.full_like(C01, -1e9))
        max_vA = torch.maximum(max_vA, vA_k.max(dim=1).values)
        max_vB = torch.maximum(max_vB, vB_k.max(dim=1).values)

        if k > 0:
            q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
            qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
            hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q),
                             -qc * torch.log2(qc) - (1.0 - qc) * torch.log2(1.0 - qc))
            H2 = H.view(B, K, 2)
            H = hq + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]

            x = q[:, :, None].expand(B, K, K)
            y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y)
            mn = torch.minimum(x, y)
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                             -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
            C4 = C.view(B, K, 2, K, 2)
            C = (hb
                 + (1.0 - mx) * C4[:, :, 0, :, 0]
                 + torch.clamp(y - x, min=0.0) * C4[:, :, 0, :, 1]
                 + torch.clamp(x - y, min=0.0) * C4[:, :, 1, :, 0]
                 + mn * C4[:, :, 1, :, 1])

    return torch.maximum(max_vA, max_vB), max_vA, max_vB

def run_attack(n, B=512, steps=900, seed=123, mode='AB'):
    N = 1 << n
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    masks = np.ones((B, N), dtype=np.float64)
    # Mix of masks:
    # 0..127: full support
    # 128..255: random sparse supports (density 0.25..0.75)
    # 256..383: union-closed-like or upper-biased supports (always include 0 and 1^n)
    # 384..511: supports where top bit=1 has smaller support than top bit=0 (classic low-q_root trap!)
    for b in range(B//4, B//2):
        dens = rng.uniform(0.25, 0.75)
        m = (rng.random(N) < dens).astype(np.float64)
        if m.sum() < 2: m[0] = m[-1] = 1.0
        masks[b] = m
    for b in range(B//2, 3*B//4):
        m = np.zeros(N, dtype=np.float64)
        k_gen = rng.integers(2, min(n + 2, 7))
        gens = rng.choice(N, size=k_gen, replace=False)
        F = {0}
        for g in gens:
            F = F | {x | int(g) for x in F} | {int(g)}
        for x in F: m[x] = 1.0
        # randomly drop 0..2 elements to break UC while staying near UC!
        if rng.random() < 0.6 and len(F) > 3:
            for drop in rng.choice(list(F), size=rng.integers(1, 3), replace=False):
                m[int(drop)] = 0.0
        if m.sum() < 2: m[0] = m[-1] = 1.0
        masks[b] = m
    for b in range(3*B//4, B):
        m = np.zeros(N, dtype=np.float64)
        # half 0 has more elements, half 1 has fewer elements
        p0 = rng.uniform(0.35, 0.85)
        p1 = rng.uniform(0.15, 0.55)
        m[:N//2] = (rng.random(N//2) < p0).astype(np.float64)
        m[N//2:] = (rng.random(N//2) < p1).astype(np.float64)
        if m[:N//2].sum() < 1: m[0] = 1.0
        if m[N//2:].sum() < 1: m[-1] = 1.0
        masks[b] = m

    masks_t = torch.tensor(masks, dtype=torch.float64)
    logits = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.04)

    best_mp = 9.0
    best_mu = None
    best_v = None
    for step in range(steps):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks_t
        mu = ex / ex.sum(dim=1, keepdim=True)
        vAB, vA, vB = eval_jensen_padded_L1(mu, n)
        viol = vAB if mode == 'AB' else vB
        p = torch.matmul(mu, bmat)
        mp = p.max(dim=1).values
        if step < 250:
            pen = 10.0
        elif step < 550:
            pen = 50.0
        else:
            pen = 250.0
        # smooth penalty + slight barrier
        loss = (mp + pen * torch.clamp(viol + 1e-6, min=0.0) + 0.5 * pen * torch.clamp(viol, min=0.0)**2).sum()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            with torch.no_grad():
                feas = viol <= 1e-6
                if feas.any():
                    f_mp = torch.where(feas, mp, torch.full_like(mp, 9.0))
                    bi = int(torch.argmin(f_mp).item())
                    if f_mp[bi].item() < best_mp:
                        best_mp = f_mp[bi].item()
                        best_mu = mu[bi].detach().clone()
                        best_v = (vAB[bi].item(), vA[bi].item(), vB[bi].item())
        if step == 550:
            for g in opt.param_groups: g['lr'] = 0.01
        elif step == 750:
            for g in opt.param_groups: g['lr'] = 0.002

    p_best = (best_mu @ bmat).numpy() if best_mu is not None else None
    print(f"n={n} mode={mode}: BEST feasible max_p = {best_mp:.6f} | viol(AB,A,B)={tuple(round(x,7) for x in best_v) if best_v else None}")
    if p_best is not None:
        print(f"  p = {np.round(p_best, 5)}")
        if best_mp < 0.505:
            nz = [(bin(u)[2:].zfill(n), round(best_mu[u].item(), 5)) for u in range(N) if best_mu[u].item() > 1e-4]
            print(f"  supp (|S|={len(nz)}): {nz[:16]}{'...' if len(nz)>16 else ''}")
    return best_mp, best_mu

print("=== TEST A: Sanity check mode='B' (half2 only) on n=4 (should hit ~0.47!) ===", flush=True)
run_attack(4, B=256, steps=700, seed=11, mode='B')

print("\n=== TEST B: RUTHLESS ATTACK on EXACT (Jensen-Padded-L1) [mode='AB'] on n=4 (2 seeds x 512) ===", flush=True)
run_attack(4, B=512, steps=1000, seed=101, mode='AB')
run_attack(4, B=512, steps=1000, seed=202, mode='AB')

print("\n=== TEST C: RUTHLESS ATTACK on EXACT (Jensen-Padded-L1) [mode='AB'] on n=5 (2 seeds x 512) ===", flush=True)
run_attack(5, B=512, steps=1000, seed=303, mode='AB')
run_attack(5, B=512, steps=1000, seed=404, mode='AB')

