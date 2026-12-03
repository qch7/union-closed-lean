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

    a_idx, b_idx, sc_idx, g_idx = [], [], [], []
    for s in range(N):
        for a in range(N):
            ka = a & s
            g = g_map[(s, ka)]
            free = (~s) & (N - 1)
            sub = free
            while True:
                b = ka | sub
                c = a | b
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
    G, a_idx, b_idx, sc_idx, g_idx, pop = precomp
    R, N = mu.shape
    mu_g = mu @ G.T
    denom = torch.where(mu_g > 1e-15, mu_g, torch.ones_like(mu_g))
    w_sab = (mu[:, a_idx] * mu[:, b_idx]) / denom[:, g_idx]
    P_CS_flat = torch.zeros((R, N * N), dtype=torch.float64)
    P_CS_flat.index_add_(1, sc_idx, w_sab)
    P_CS = P_CS_flat.view(R, N, N)
    P_C = torch.einsum('kn,rnc->rkc', w_S, P_CS)
    P_C_safe = torch.clamp(P_C, min=1e-15)
    H_C = -torch.sum(P_C * torch.log2(P_C_safe), dim=2)
    mu_safe = torch.clamp(mu, min=1e-15)
    H_A = -torch.sum(mu * torch.log2(mu_safe), dim=1)
    # Also compute exact 1st derivative at alpha -> 1^-:
    # P_C(1-eps) = (1 - n*eps)*mu + eps * sum_{|s|=n-1} P_CS[:, s, :] + O(eps^2)
    # Wait: if sum P_CS puts mass where mu=0, deriv = +inf!
    # So we use alpha=0.9999 as well in w_S!
    return H_C - H_A[:, None], H_A

def min_p_for_n(n, R=64, steps=1200):
    precomp = precompute_sync_indices(n)
    M = marginals_matrix(n)
    alphas_np = np.concatenate([[0.0], np.linspace(0.05, 0.95, 19), [0.98, 0.995, 0.9995]])
    alphas = torch.tensor(alphas_np, dtype=torch.float64)
    pop = precomp[-1]
    a_col = alphas[:, None]
    w_S = (a_col ** pop[None, :]) * ((1.0 - a_col) ** (n - pop[None, :]))

    N = 1 << n
    torch.manual_seed(2026 + n)
    logits = torch.randn((R, N), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.06)

    for step in range(steps):
        opt.zero_grad()
        mu = torch.softmax(logits, dim=1)
        gains, H_A = eval_all_alphas_batched(mu, n, precomp, w_S)
        # normalized gains: gains / (1 - alpha) so alpha=0.9995 has full gradient!
        scale = torch.clamp(1.0 - alphas, min=1e-4)[None, :]
        ngains = gains / (scale * torch.clamp(H_A[:, None], min=0.05))
        max_ng = torch.max(ngains, dim=1).values
        margs = mu @ M.T
        max_p = torch.max(margs, dim=1).values
        w_pen = 50.0 if step < 400 else (500.0 if step < 800 else 5000.0)
        pen = w_pen * torch.relu(max_ng + 1e-5) ** 2
        pen_H = 50.0 * torch.relu(0.1 - H_A) ** 2
        loss = torch.sum(max_p + pen + pen_H)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mu = torch.softmax(logits, dim=1)
        gains, H_A = eval_all_alphas_batched(mu, n, precomp, w_S)
        scale = torch.clamp(1.0 - alphas, min=1e-4)[None, :]
        ngains = gains / (scale * H_A[:, None])
        max_ng = torch.max(ngains, dim=1).values
        margs = mu @ M.T
        max_p = torch.max(margs, dim=1).values
        valid = (max_ng <= 1e-4) & (H_A > 0.1)
        if not torch.any(valid):
            print(f"n={n}: NO VALID mu found! (min max_ng = {max_ng.min().item():.6f})", flush=True)
            return
        max_p_v = torch.where(valid, max_p, torch.full_like(max_p, 9.0))
        idx = torch.argmin(max_p_v).item()
        print(f"n={n}: min max_p = {max_p[idx].item():.6f}  (H={H_A[idx].item():.4f}, max_ng={max_ng[idx].item():+.2e}, dH0/H={gains[idx,0].item()/H_A[idx].item():+.5f}, dH9995/((1-a)H)={ngains[idx,-1].item():+.5f})", flush=True)
        mu_best = mu[idx].numpy()
        supp = [(bin(x)[2:].zfill(n), round(float(mu_best[x]), 4)) for x in range(N) if mu_best[x] > 1e-3]
        print(f"     margs = {np.round(margs[idx].numpy(), 4)}", flush=True)
        print(f"     supp  = {supp}", flush=True)

for n in [2, 3, 4]:
    min_p_for_n(n, R=64 if n <= 3 else 48, steps=1200)
