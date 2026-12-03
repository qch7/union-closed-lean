import torch
import numpy as np
import math, time

def precompute_sync_indices(n):
    N = 1 << n
    pop = np.array([bin(s).count('1') for s in range(N)], dtype=np.int64)
    g_map = {}
    g_count = 0
    g_x_rows = []
    for s in range(N):
        for x in range(N):
            k = x & s
            if (s, k) not in g_map:
                g_map[(s, k)] = g_count
                g_count += 1
            g_x_rows.append((g_map[(s, k)], x))
    G = np.zeros((g_count, N), dtype=np.float64)
    for g, x in g_x_rows:
        G[g, x] = 1.0

    # Build scatter matrix SC of shape (N*N, T) or use index_add_ on batched tensor!
    # Wait: even simpler! T = 6^n. For n=2:36, n=3:216, n=4:1296.
    # Matrix S_mat of shape (N*N, T) might be small for n<=3, or use index_add_ along dim=1 on (R, N*N)!
    s_idx, a_idx, b_idx, sc_idx, g_idx = [], [], [], [], []
    for s in range(N):
        for a in range(N):
            ka = a & s
            g = g_map[(s, ka)]
            free = (~s) & (N - 1)
            sub = free
            while True:
                b = ka | sub
                c = a | b
                s_idx.append(s)
                a_idx.append(a)
                b_idx.append(b)
                sc_idx.append(s * N + c)
                g_idx.append(g)
                if sub == 0:
                    break
                sub = (sub - 1) & free

    return (
        torch.tensor(G, dtype=torch.float64),
        torch.tensor(a_idx, dtype=torch.long),
        torch.tensor(b_idx, dtype=torch.long),
        torch.tensor(sc_idx, dtype=torch.long),
        torch.tensor(g_idx, dtype=torch.long),
        torch.tensor(pop, dtype=torch.float64),
    )

def marginals_matrix(n):
    N = 1 << n
    M = np.zeros((n, N), dtype=np.float64)
    for x in range(N):
        for i in range(n):
            if (x >> i) & 1:
                M[i, x] = 1.0
    return torch.tensor(M, dtype=torch.float64)

def eval_all_alphas_batched(mu, n, precomp, w_S):
    """
    mu: (R, N)
    w_S: (K, N)
    Returns gains: (R, K) = H(C^(alpha)) - H(A), and H_A: (R,)
    """
    G, a_idx, b_idx, sc_idx, g_idx, pop = precomp
    R, N = mu.shape
    # mu_g: (R, g_count)
    mu_g = mu @ G.T
    denom = torch.where(mu_g > 1e-15, mu_g, torch.ones_like(mu_g))
    w_sab = (mu[:, a_idx] * mu[:, b_idx]) / denom[:, g_idx]  # (R, T)
    P_CS_flat = torch.zeros((R, N * N), dtype=torch.float64)
    P_CS_flat.index_add_(1, sc_idx, w_sab)
    P_CS = P_CS_flat.view(R, N, N)  # (R, s, c)
    # P_C: (R, K, N) = einsum('kn,rnc->rkc', w_S, P_CS)
    P_C = torch.einsum('kn,rnc->rkc', w_S, P_CS)
    P_C_safe = torch.clamp(P_C, min=1e-15)
    H_C = -torch.sum(P_C * torch.log2(P_C_safe), dim=2)  # (R, K)
    mu_safe = torch.clamp(mu, min=1e-15)
    H_A = -torch.sum(mu * torch.log2(mu_safe), dim=1)  # (R,)
    return H_C - H_A[:, None], H_A

def search_worst_mu_batched(n, p_cap, R=40, steps=600):
    precomp = precompute_sync_indices(n)
    M = marginals_matrix(n)
    alphas_np = np.concatenate([np.linspace(0.0, 0.98, 25), [0.995, 0.999]])
    alphas = torch.tensor(alphas_np, dtype=torch.float64)
    pop = precomp[-1]
    a_col = alphas[:, None]
    w_S = (a_col ** pop[None, :]) * ((1.0 - a_col) ** (n - pop[None, :]))  # (K, N)

    N = 1 << n
    torch.manual_seed(1000 * n + int(p_cap * 1000))
    logits = torch.randn((R, N), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.08)

    for step in range(steps):
        opt.zero_grad()
        mu = torch.softmax(logits, dim=1)
        gains, H_A = eval_all_alphas_batched(mu, n, precomp, w_S)
        beta = 40.0 if step < 300 else 150.0
        smax = torch.logsumexp(beta * gains, dim=1) / beta  # (R,)
        margs = mu @ M.T  # (R, n)
        pen = 80.0 * torch.sum(torch.relu(margs - p_cap) ** 2, dim=1)
        # Penalize tiny H_A so we don't collapse to delta_0
        pen_H = 5.0 * torch.relu(0.1 - H_A) ** 2
        loss = torch.sum(smax / torch.clamp(H_A, min=0.05) + pen + pen_H)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mu = torch.softmax(logits, dim=1)
        margs = mu @ M.T
        gains, H_A = eval_all_alphas_batched(mu, n, precomp, w_S)
        valid = (torch.max(margs, dim=1).values <= p_cap + 1e-4) & (H_A > 0.05)
        if not torch.any(valid):
            return None, None, None, None
        ratios = torch.max(gains, dim=1).values / H_A
        ratios[~valid] = 1e9
        best_r = torch.argmin(ratios).item()
        return (
            ratios[best_r].item(),
            mu[best_r].numpy(),
            gains[best_r].numpy(),
            H_A[best_r].item(),
        )

t0 = time.time()
for n in [2, 3, 4]:
    print(f"\n=== n = {n} (t={time.time()-t0:.1f}s) ===", flush=True)
    for p_cap in [0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.495]:
        R = 48 if n <= 3 else 32
        steps = 600 if n <= 3 else 500
        mg, mu, gains, HA = search_worst_mu_batched(n, p_cap, R=R, steps=steps)
        if mu is not None:
            M = marginals_matrix(n).numpy()
            margs = M @ mu
            print(f"  p_cap={p_cap:.3f}: min max_a [dH/H] = {mg:+.6f}  (max_p={margs.max():.4f}, H={HA:.4f}, dH_a0={gains[0]:+.5f}, dH_max={gains.max():+.5f})", flush=True)
            if mg <= 0.005:
                supp = [(bin(x)[2:].zfill(n), round(float(mu[x]), 4)) for x in range(1<<n) if mu[x] > 1e-3]
                print(f"     worst mu: {supp}", flush=True)
        else:
            print(f"  p_cap={p_cap:.3f}: no valid mu", flush=True)
