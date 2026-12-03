import math
import numpy as np
import torch
from scipy.optimize import minimize

def h_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

# 1. Exact threshold of (L1-ind) on 1-block mixtures over {0} u [0.5, 1]:
#    Wait: maximize E[f_L1(X, Y)] s.t. E[X] <= p_cap, AND E[h(X)] >= 0.01 (so it doesn't cheat with X in {0, 1}!)
print("=== PART 1: Exact 1-block threshold of (L1-ind) over {0} u [0.5, 1] ===", flush=True)
xs = np.concatenate([[0.0], np.linspace(0.5, 1.0, 51)])
m = len(xs); hs = h_np(xs)
F_ind = np.zeros((m, m))
for i in range(m):
    for j in range(m):
        x, y = xs[i], xs[j]
        F_ind[i, j] = hs[i] + hs[j] - 2.0 * h_np(x + y - x * y)

for p_cap in [0.43, 0.425, 0.421, 0.420, 0.415, 0.40]:
    best = -1e9; best_w = None
    rng = np.random.default_rng(11)
    for _ in range(30):
        w0 = rng.dirichlet(np.ones(m))
        res = minimize(
            lambda w: -(w @ F_ind @ w), w0,
            bounds=[(0, 1)]*m,
            constraints=[
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                {'type': 'ineq', 'fun': lambda w: p_cap - np.dot(w, xs)},
                {'type': 'ineq', 'fun': lambda w: np.dot(w, hs) - 0.1}
            ],
            method='SLSQP', options={'maxiter': 400, 'ftol': 1e-12}
        )
        if -res.fun > best:
            best = -res.fun; best_w = res.x
    supp = [(round(float(xs[i]), 3), round(float(best_w[i]), 4)) for i in range(m) if best_w[i] > 1e-3]
    print(f"  p_cap={p_cap:.3f}: max E[f_L1(X,Y)] = {best:+.6f}, mean={np.dot(best_w, xs):.5f}, supp={supp}", flush=True)

# 2. Test (L1-como) and (L1-gstar) on finite n = 2, 3, 4, 5!
def eval_L1_rule(alpha_list, zero_mask_list, n, rule="como"):
    B = alpha_list[0].shape[0]
    N = 1 << n
    H_next = torch.zeros((B, N), dtype=torch.float64)
    C_next = torch.zeros((B, N, N), dtype=torch.float64)
    q_list = [None] * n
    for k in range(n - 1, -1, -1):
        K = 1 << k
        H0_c = H_next[:, 0::2]; H1_c = H_next[:, 1::2]
        idx_s = torch.arange(K, dtype=torch.long)
        C01_c = C_next[:, 2*idx_s, 2*idx_s+1]
        rhs = H0_c + H1_c - 2.0 * C01_c
        q_min = torch.sigmoid(-rhs * math.log(2.0))
        q_pos = q_min + (1.0 - q_min) * torch.sigmoid(alpha_list[k])
        zm = zero_mask_list[k]
        qk = torch.where(zm, torch.zeros_like(q_pos), q_pos)
        q_list[k] = qk
        hk_bit = torch.where(zm | (qk > 1.0 - 1e-12), torch.zeros_like(qk), h_t(qk))
        Hk = hk_bit + (1.0 - qk) * H0_c + qk * H1_c

        C4 = C_next.view(B, K, 2, K, 2)
        c00 = C4[:, :, 0, :, 0]; c01 = C4[:, :, 0, :, 1]
        c10 = C4[:, :, 1, :, 0]; c11 = C4[:, :, 1, :, 1]
        x = qk[:, :, None].expand(B, K, K)
        y = qk[:, None, :].expand(B, K, K)
        if rule == "como":
            t = 1.0 - torch.maximum(x, y)
        elif rule == "gstar":
            t_lo = torch.clamp(1.0 - x - y, min=0.0)
            t_hi = 1.0 - torch.maximum(x, y)
            t = torch.minimum(torch.maximum(torch.full_like(t_lo, 0.5), t_lo), t_hi)
        elif rule == "anti":
            t = torch.clamp(1.0 - x - y, min=0.0)
        a00 = t; a01 = torch.clamp((1-x)-t, min=0.0); a10 = torch.clamp((1-y)-t, min=0.0); a11 = torch.clamp(t+x+y-1, min=0.0)
        Ck = torch.where((t < 1e-12) | (t > 1.0 - 1e-12), torch.zeros_like(t), h_t(1.0 - t)) \
             + a00*c00 + a01*c01 + a10*c10 + a11*c11
        H_next = Hk; C_next = Ck

    mu = torch.ones((B, 1), dtype=torch.float64)
    for k in range(n):
        qk = q_list[k]
        mu = torch.stack([mu*(1-qk), mu*qk], dim=2).reshape(B, 2*mu.shape[1])
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    p_vec = torch.matmul(mu, bmat)
    return torch.max(p_vec, dim=1).values, p_vec, H_next[:, 0], mu

print("\n=== PART 2: Threshold of (L1-como) and (L1-gstar) for n=2, 3, 4, 5 ===", flush=True)
for rule in ["como", "gstar"]:
    print(f"--- Rule: {rule} ---", flush=True)
    for n, B, steps in [(2, 200, 200), (3, 300, 250), (4, 300, 250), (5, 140, 200)]:
        torch.manual_seed(400 + n)
        p_zeros = torch.linspace(0.0, 0.7, B)
        zms = [torch.rand((B, 1 << k)) < (p_zeros * ((k+1)/n)**1.2)[:, None] for k in range(n)]
        zms[0][:, 0] = False
        alphas = [torch.randn((B, 1 << k), dtype=torch.float64) * 2.0 - 2.0 for k in range(n)]
        for a in alphas: a.requires_grad_(True)
        opt = torch.optim.Adam(alphas, lr=0.1)
        for step in range(steps):
            opt.zero_grad()
            mp, pv, H0, mu = eval_L1_rule(alphas, zms, n, rule=rule)
            loss = torch.sum(mp + 10.0 * torch.relu(0.05 - H0)**2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mp, pv, H0, mu = eval_L1_rule(alphas, zms, n, rule=rule)
            ok = H0 >= 0.01
            idxs = torch.where(ok)[0]
            bi = idxs[torch.argmin(mp[idxs])].item()
            print(f"  ({rule}) n={n}: MIN max_p = {mp[bi].item():.6f} (H0={H0[bi].item():.4f}), p_vec={np.round(pv[bi].numpy(), 4)}", flush=True)
