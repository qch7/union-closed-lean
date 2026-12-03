import math, numpy as np, torch

def eval_padded_L1_como(mu, n):
    """
    EXACT differentiable evaluator of (Padded-L1-como):
    For each active node (k, s) (m(s0) > 0, m(s1) > 0):
      viol(k, s) = C(mu_{s0}, mu_{s1}) + E_{(X,Y)~pi_como(mu_{s0}, mu_{s1})}[ max(0, log2(mu(X)/mu(Y))) ] - H(mu_{s1})
    Notice we can compute C_pad(s, t) = C(mu_s, mu_t) + E_{pi_como(mu_s, mu_t)}[ max(0, log2(mu(X)/mu(Y))) ]
    by the EXACT SAME bottom-up DP, simply initializing at the leaves k = n with:
      C_pad_n(x, y) = max(0, log2(mu(x)) - log2(mu(y)))   [for mu(x) > 0, mu(y) > 0]!
    While H_n(x) = 0, and H_k(s) = C_n_pure(s, s) = Shannon entropy of mu_s!
    """
    B = mu.shape[0]
    N = 1 << n
    log_mu = torch.log2(torch.clamp(mu, min=1e-30))
    # Initialize leaf matrix C_pad[b, x, y] = max(0, log2(mu[b, x]) - log2(mu[b, y]))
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
        C_s0_s1 = C_pad[:, idx0, idx1]
        H_s1 = H[:, idx1]
        viol_k = torch.where(active, C_s0_s1 - H_s1, torch.full_like(C_s0_s1, -1e9))
        max_viol = torch.maximum(max_viol, viol_k.max(dim=1).values)

        if k > 0:
            mk = ms[k]
            q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
            # Update H_k(s) = h(q) + (1-q)*H_{k+1}(s0) + q*H_{k+1}(s1)
            qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
            hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q), -qc*torch.log2(qc) - (1-qc)*torch.log2(1-qc))
            H2 = H.view(B, K, 2)
            H = hq + (1.0 - q)*H2[:, :, 0] + q*H2[:, :, 1]

            x = q[:, :, None].expand(B, K, K)
            y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y)
            mn = torch.minimum(x, y)
            a00 = 1.0 - mx
            a01 = torch.clamp(y - x, min=0.0)
            a10 = torch.clamp(x - y, min=0.0)
            a11 = mn
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx), -xc*torch.log2(xc) - (1-xc)*torch.log2(1-xc))
            C4 = C_pad.view(B, K, 2, K, 2)
            C_pad = hb + a00*C4[:, :, 0, :, 0] + a01*C4[:, :, 0, :, 1] + a10*C4[:, :, 1, :, 0] + a11*C4[:, :, 1, :, 1]
    return max_viol

# 0. Sanity check: for any uniform UC family, max_viol must be <= 0!
# Also verify on a concrete padded uniform set that our DP matches exact Uniform (L1-como) on {0,1}^{n+L}!
mu_test = torch.tensor([[0.125, 0.125, 0.25, 0.5]], dtype=torch.float64) # r = [0, 0, 1, 2] on n=2!
print(f"Sanity check mu=[1/8,1/8,1/4,1/2] (r=[0,0,1,2]): padded viol = {eval_padded_L1_como(mu_test, 2).item():.6f}", flush=True)
# Explicit uniform set on n=4 (2+2 bits): 00->00, 01->00, 10->{00,10}, 11->{00,01,10,11} (size 8)
S_ex = torch.zeros((1, 16), dtype=torch.float64)
for s in ['0000', '0100', '1000', '1010', '1100', '1101', '1110', '1111']:
    S_ex[0, int(s, 2)] = 1.0 / 8.0
print(f"Sanity check EXPLICIT 4-bit uniform set: viol = {eval_padded_L1_como(S_ex, 4).item():.6f} (must match!)", flush=True)

# 1. AGGRESSIVE CONTINUOUS OPTIMIZATION OF (Padded-L1-como) ON n = 3, 4, 5!
#    Try both FULL support (all 2^n > 0) AND random/UC zero-masks (since zeroing out elements changes active nodes)!
for n in [3, 4, 5]:
    N = 1 << n
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    torch.manual_seed(42 + n)
    rng = np.random.default_rng(42 + n)

    # Create batch of B = 256 masks: 64 full-support + 96 random sparse + 96 UC-like / Checkpoint-5 masks!
    B = 256
    masks = torch.ones((B, N), dtype=torch.float64)
    for b in range(64, 160):
        # random sparse mask
        probs = np.array([0.85 if bin(u).count('1') <= n//2 else 0.35 for u in range(N)])
        m = (rng.random(N) < probs).astype(np.float64)
        if m.sum() < 3: m[0] = m[1] = m[2] = 1.0
        masks[b] = torch.tensor(m)
    for b in range(160, 256):
        # random union-closed mask + maybe drop 1-2 elements
        gens = rng.choice(N, size=rng.integers(2, min(6, N)), replace=False)
        m = np.zeros(N, dtype=np.float64); m[0] = 1.0
        for g in gens:
            cur = np.where(m > 0)[0]; m[g] = 1.0
            for c in cur: m[c | g] = 1.0
        if rng.random() < 0.5 and m.sum() > 3:
            # drop 1 random nonzero element (non-UC support!)
            nz = np.where(m > 0)[0]
            m[rng.choice(nz)] = 0.0
        masks[b] = torch.tensor(m)

    logits = torch.randn((B, N), dtype=torch.float64) * 1.5
    logits.requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)

    best_mp = 1.0; best_mu = None; best_viol = 1e9
    for step in range(400):
        opt.zero_grad()
        # Masked softmax
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
        mu = ex / ex.sum(dim=1, keepdim=True)
        viol = eval_padded_L1_como(mu, n)
        ps = torch.matmul(mu, bmat)
        mp = ps.max(dim=1).values
        # Penalize viol > 0 strongly, and push mp down!
        lam_pen = 5.0 if step < 150 else (25.0 if step < 300 else 100.0)
        loss = (mp + lam_pen * torch.clamp(viol + 1e-4, min=0.0)).sum()
        loss.backward()
        opt.step()

        with torch.no_grad():
            feas = viol <= 1e-6
            if feas.any():
                f_mp = torch.where(feas, mp, torch.full_like(mp, 9.0))
                bi = int(torch.argmin(f_mp).item())
                if f_mp[bi].item() < best_mp:
                    best_mp = f_mp[bi].item()
                    best_mu = mu[bi].detach().clone()
                    best_viol = viol[bi].item()

    print(f"\n=== n = {n} (B={B} masks, 400 Adam steps): best feasible max_p = {best_mp:.6f} (viol={best_viol:.2e}) ===", flush=True)
    if best_mu is not None and best_mp < 0.4999:
        ps = (best_mu @ bmat).numpy()
        print(f"  *** COUNTEREXAMPLE FOUND BELOW 0.50!! *** max_p = {best_mp:.6f}, p = {np.round(ps, 5)}")
        nz = [(bin(u)[2:].zfill(n), round(best_mu[u].item(), 5)) for u in range(N) if best_mu[u].item() > 1e-5]
        print(f"  support ({len(nz)}): {nz}")
    else:
        print(f"  ZERO counterexamples below 0.500000 found! (best feasible = {best_mp:.6f})")
