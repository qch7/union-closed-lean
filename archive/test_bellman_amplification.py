import math
import numpy as np
import torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

# Reproduce and INSPECT the exact d=2, m=3 (0.475911) solution!
def batch_pairwise_V(mu_leaves, m, rule="bellman"):
    B, L, N = mu_leaves.shape
    qs = []
    for k in range(m):
        K = 1 << k; rem = N // (2 * K)
        m_k1 = mu_leaves.view(B, L, 2 * K, rem).sum(dim=3).view(B, L, K, 2)
        m_k = m_k1.sum(dim=3)
        q = m_k1[:, :, :, 1] / torch.where(m_k > 1e-12, m_k, torch.ones_like(m_k))
        qs.append(q)
    V = torch.zeros((B, L, L, N, N), dtype=torch.float64)
    for k in range(m - 1, -1, -1):
        K = 1 << k
        V4 = V.view(B, L, L, K, 2, K, 2)
        v00 = V4[:, :, :, :, 0, :, 0]; v01 = V4[:, :, :, :, 0, :, 1]
        v10 = V4[:, :, :, :, 1, :, 0]; v11 = V4[:, :, :, :, 1, :, 1]
        dV = v00 + v11 - v01 - v10
        qk = qs[k]
        x = qk[:, :, None, :, None].expand(B, L, L, K, K)
        y = qk[:, None, :, None, :].expand(B, L, L, K, K)
        if rule == "bellman":
            t_lo = torch.clamp(1.0 - x - y, min=0.0)
            t_hi = 1.0 - torch.maximum(x, y)
            t = torch.minimum(torch.maximum(torch.sigmoid(dV * math.log(2.0)), t_lo), t_hi)
        elif rule == "como":
            t = 1.0 - torch.maximum(x, y)
        a00 = t
        a01 = torch.clamp((1.0 - x) - t, min=0.0)
        a10 = torch.clamp((1.0 - y) - t, min=0.0)
        a11 = torch.clamp(t + x + y - 1.0, min=0.0)
        V = torch.where((t < 1e-12) | (t > 1.0 - 1e-12), torch.zeros_like(t), h_t(1.0 - t)) \
            + a00 * v00 + a01 * v01 + a10 * v10 + a11 * v11
    return V[:, :, :, 0, 0]

def build_mbit_leaves(alpha_l, zm_l, m, rule="bellman"):
    B, L = alpha_l[0].shape[:2]
    N = 1 << m
    Hn = torch.zeros((B, L, N), dtype=torch.float64)
    Vn = torch.zeros((B, L, N, N), dtype=torch.float64)
    q_list = [None] * m
    for k in range(m - 1, -1, -1):
        K = 1 << k
        H0 = Hn[:, :, 0::2]; H1 = Hn[:, :, 1::2]
        idx_s = torch.arange(K, dtype=torch.long)
        V01 = Vn[:, :, 2*idx_s, 2*idx_s+1]
        q_min = torch.sigmoid(-(H0 + H1 - 2.0 * V01) * math.log(2.0))
        q_pos = q_min + (1.0 - q_min) * torch.sigmoid(alpha_l[k])
        zm = zm_l[k]
        qk = torch.where(zm, torch.zeros_like(q_pos), q_pos)
        q_list[k] = qk
        hk_bit = torch.where(zm | (qk > 1.0 - 1e-12), torch.zeros_like(qk), h_t(qk))
        Hk = hk_bit + (1.0 - qk) * H0 + qk * H1

        V4 = Vn.view(B, L, K, 2, K, 2)
        v00 = V4[:, :, :, 0, :, 0]; v01 = V4[:, :, :, 0, :, 1]
        v10 = V4[:, :, :, 1, :, 0]; v11 = V4[:, :, :, 1, :, 1]
        dV = v00 + v11 - v01 - v10
        x = qk[:, :, :, None].expand(B, L, K, K)
        y = qk[:, :, None, :].expand(B, L, K, K)
        if rule == "bellman":
            t_lo = torch.clamp(1.0 - x - y, min=0.0)
            t_hi = 1.0 - torch.maximum(x, y)
            t = torch.minimum(torch.maximum(torch.sigmoid(dV * math.log(2.0)), t_lo), t_hi)
        elif rule == "como":
            t = 1.0 - torch.maximum(x, y)
        Vk = torch.where((t < 1e-12) | (t > 1.0 - 1e-12), torch.zeros_like(t), h_t(1.0 - t)) \
             + t*v00 + torch.clamp(1-x-t,min=0)*v01 + torch.clamp(1-y-t,min=0)*v10 + torch.clamp(t+x+y-1,min=0)*v11
        Hn = Hk; Vn = Vk

    mu = torch.ones((B, L, 1), dtype=torch.float64)
    for k in range(m):
        qk = q_list[k]
        mu = torch.stack([mu*(1-qk), mu*qk], dim=3).reshape(B, L, 2*mu.shape[2])
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    p_leaf = torch.matmul(mu, bmat)
    return mu, Hn[:, :, 0], p_leaf

# Inspect 2-leaf M->inf with H_leaf >= 0.05 (no trivial all-zero cheat!) for m = 2, 3, 4 under BOTH bellman AND como!
for rule in ["bellman", "como"]:
    print(f"\n=== 2-LEAF M->inf (H >= 0.05) under {rule} ===", flush=True)
    for m, B, steps in [(2, 300, 350), (3, 250, 350), (4, 80, 250)]:
        torch.manual_seed(1234 + m)
        zm_l = [torch.rand((B, 2, 1 << k)) < (0.40 if k == m - 1 else 0.20) for k in range(m)]
        alpha_l = [torch.randn((B, 2, 1 << k), dtype=torch.float64, requires_grad=True) for k in range(m)]
        aq = torch.randn(B, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam(alpha_l + [aq], lr=0.08)
        for step in range(steps):
            opt.zero_grad()
            mu_l, H_l, p_l = build_mbit_leaves(alpha_l, zm_l, m, rule=rule)
            V_l = batch_pairwise_V(mu_l, m, rule=rule)
            Delta = H_l[:, 0] + H_l[:, 1] - 2.0 * V_l[:, 0, 1]
            q = torch.sigmoid(aq) * 0.5
            p_mix = (1.0 - q)[:, None] * p_l[:, 0] + q[:, None] * p_l[:, 1]
            max_p = torch.maximum(q, torch.max(p_mix, dim=1).values)
            H_tot = (1.0 - q) * H_l[:, 0] + q * H_l[:, 1]
            w_pen = 50.0 if step < steps // 3 else 4000.0
            loss = torch.sum(max_p + w_pen * torch.relu(-Delta + 1e-4)**2 + 100.0 * torch.relu(0.1 - H_tot)**2)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mu_l, H_l, p_l = build_mbit_leaves(alpha_l, zm_l, m, rule=rule)
            V_l = batch_pairwise_V(mu_l, m, rule=rule)
            Delta = H_l[:, 0] + H_l[:, 1] - 2.0 * V_l[:, 0, 1]
            q = torch.sigmoid(aq) * 0.5
            p_mix = (1.0 - q)[:, None] * p_l[:, 0] + q[:, None] * p_l[:, 1]
            max_p = torch.maximum(q, torch.max(p_mix, dim=1).values)
            H_tot = (1.0 - q) * H_l[:, 0] + q * H_l[:, 1]
            ok = (Delta >= -1e-4) & (H_tot >= 0.05)
            idxs = torch.where(ok)[0]
            bi = idxs[torch.argmin(max_p[idxs])].item()
            print(f"  m={m}: MIN max_p = {max_p[bi].item():.6f}, q={q[bi].item():.4f}, Delta={Delta[bi].item():+.4f}, H0={H_l[bi,0].item():.3f}, H1={H_l[bi,1].item():.3f}, V01={V_l[bi,0,1].item():.3f}", flush=True)
            print(f"       p0={np.round(p_l[bi,0].numpy(), 4)}, p1={np.round(p_l[bi,1].numpy(), 4)}, pmix={np.round(p_mix[bi].numpy(), 4)}", flush=True)
            if m <= 3:
                for j in [0, 1]:
                    mv = mu_l[bi, j].numpy()
                    supp = [(bin(u)[2:].zfill(m), round(float(mv[u]), 3)) for u in range(1 << m) if mv[u] > 5e-3]
                    print(f"       leaf {j}: {supp}", flush=True)
