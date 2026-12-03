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

def eval_combo_batched(mu, n, precomp, w_S_pair, w0):
    G, a_idx, b_idx, sc_idx, g_idx, pop = precomp
    R, N = mu.shape
    mu_g = mu @ G.T
    denom = torch.where(mu_g > 1e-15, mu_g, torch.ones_like(mu_g))
    w_sab = (mu[:, a_idx] * mu[:, b_idx]) / denom[:, g_idx]
    P_CS_flat = torch.zeros((R, N * N), dtype=torch.float64)
    P_CS_flat.index_add_(1, sc_idx, w_sab)
    P_CS = P_CS_flat.view(R, N, N)
    P_C = torch.einsum('kn,rnc->rkc', w_S_pair, P_CS) # (R, 2, N)
    P_C_safe = torch.clamp(P_C, min=1e-15)
    H_C = -torch.sum(P_C * torch.log2(P_C_safe), dim=2) # (R, 2)
    mu_safe = torch.clamp(mu, min=1e-15)
    H_A = -torch.sum(mu * torch.log2(mu_safe), dim=1)
    d0 = H_C[:, 0] - H_A
    da = H_C[:, 1] - H_A
    combo = w0 * d0 + (1.0 - w0) * da
    return combo, d0, da, H_A

def test_linear_combo(n, p_cap, alpha, w0, R=64, steps=1000):
    precomp = precompute_sync_indices(n)
    M = marginals_matrix(n)
    pop = precomp[-1]
    alphas = torch.tensor([0.0, alpha], dtype=torch.float64)
    a_col = alphas[:, None]
    w_S_pair = (a_col ** pop[None, :]) * ((1.0 - a_col) ** (n - pop[None, :]))

    N = 1 << n
    torch.manual_seed(777 * n + int(p_cap * 1000))
    # Initialize half uniform-ish, half sparse/spiky (to catch 3-layer & mixtures!)
    init = torch.randn((R, N), dtype=torch.float64)
    init[:R//2, 0] += 3.0
    logits = init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.06)

    for step in range(steps):
        opt.zero_grad()
        mu = torch.softmax(logits, dim=1)
        combo, d0, da, H_A = eval_combo_batched(mu, n, precomp, w_S_pair, w0)
        ratio = combo / torch.clamp(H_A, min=0.02)
        margs = mu @ M.T
        w_pen = 100.0 if step < 400 else (1000.0 if step < 750 else 8000.0)
        pen = w_pen * torch.sum(torch.relu(margs - p_cap) ** 2, dim=1)
        pen_H = 50.0 * torch.relu(0.05 - H_A) ** 2
        loss = torch.sum(ratio + pen + pen_H)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mu = torch.softmax(logits, dim=1)
        combo, d0, da, H_A = eval_combo_batched(mu, n, precomp, w_S_pair, w0)
        margs = mu @ M.T
        valid = (torch.max(margs, dim=1).values <= p_cap + 2e-4) & (H_A > 0.05)
        if not torch.any(valid):
            print(f"  n={n} p={p_cap}: NO VALID", flush=True)
            return
        ratios = torch.where(valid, combo / H_A, torch.full_like(H_A, 9.0))
        idx = torch.argmin(ratios).item()
        print(f"  n={n} p={p_cap:.3f} (a={alpha}, w0={w0:.3f}): min combo/H = {ratios[idx].item():+.6f}  (d0/H={d0[idx].item()/H_A[idx].item():+.5f}, da/H={da[idx].item()/H_A[idx].item():+.5f}, H={H_A[idx].item():.4f}, max_p={margs[idx].max().item():.4f})", flush=True)
        if ratios[idx].item() < 0.005:
            mu_b = mu[idx].numpy()
            supp = [(bin(x)[2:].zfill(n), round(float(mu_b[x]), 4)) for x in range(N) if mu_b[x] > 2e-3]
            print(f"     worst mu: {supp[:10]}", flush=True)

configs = [
    (0.384, 0.72, 0.571),
    (0.388, 0.78, 0.514),
    (0.392, 0.84, 0.437),
    (0.396, 0.90, 0.329),
]
for p_cap, alpha, w0 in configs:
    print(f"\n=== Testing linear combo at p_cap={p_cap}, alpha={alpha}, w0={w0} ===", flush=True)
    for n in [2, 3, 4]:
        test_linear_combo(n, p_cap, alpha, w0, R=64 if n <= 3 else 48, steps=1000)
