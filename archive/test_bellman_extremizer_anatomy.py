import math
import numpy as np
import torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def eval_manifold_batch(alpha_list, zero_mask_list, n):
    B = alpha_list[0].shape[0]
    N = 1 << n
    H_next = torch.zeros((B, N), dtype=torch.float64)
    V_next = torch.zeros((B, N, N), dtype=torch.float64)
    q_list = [None] * n

    for k in range(n - 1, -1, -1):
        K = 1 << k
        H0_c = H_next[:, 0::2]
        H1_c = H_next[:, 1::2]
        idx_s = torch.arange(K, dtype=torch.long)
        V01_c = V_next[:, 2 * idx_s, 2 * idx_s + 1]
        rhs = H0_c + H1_c - 2.0 * V01_c
        q_min = torch.sigmoid(-rhs * math.log(2.0))
        u = torch.sigmoid(alpha_list[k])
        q_pos = q_min + (1.0 - q_min) * u
        zm = zero_mask_list[k]
        qk = torch.where(zm, torch.zeros_like(q_pos), q_pos)
        q_list[k] = qk

        hk_bit = torch.where(zm | (qk > 1.0 - 1e-12), torch.zeros_like(qk), h_t(qk))
        Hk = hk_bit + (1.0 - qk) * H0_c + qk * H1_c

        V4 = V_next.view(B, K, 2, K, 2)
        v00 = V4[:, :, 0, :, 0]; v01 = V4[:, :, 0, :, 1]
        v10 = V4[:, :, 1, :, 0]; v11 = V4[:, :, 1, :, 1]
        dV = v00 + v11 - v01 - v10
        x = qk[:, :, None].expand(B, K, K)
        y = qk[:, None, :].expand(B, K, K)
        t_lo = torch.clamp(1.0 - x - y, min=0.0)
        t_hi = 1.0 - torch.maximum(x, y)
        t_unc = torch.sigmoid(dV * math.log(2.0))
        t = torch.minimum(torch.maximum(t_unc, t_lo), t_hi)
        a00 = t
        a01 = torch.clamp((1.0 - x) - t, min=0.0)
        a10 = torch.clamp((1.0 - y) - t, min=0.0)
        a11 = torch.clamp(t + x + y - 1.0, min=0.0)
        Vk = torch.where((t < 1e-12) | (t > 1.0 - 1e-12), torch.zeros_like(t), h_t(1.0 - t)) \
             + a00 * v00 + a01 * v01 + a10 * v10 + a11 * v11

        H_next = Hk
        V_next = Vk

    mu = torch.ones((B, 1), dtype=torch.float64)
    for k in range(n):
        qk = q_list[k]
        m0 = mu * (1.0 - qk)
        m1 = mu * qk
        mu = torch.stack([m0, m1], dim=2).reshape(B, 2 * mu.shape[1])

    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    p_vec = torch.matmul(mu, bmat)
    max_p = torch.max(p_vec, dim=1).values
    return max_p, p_vec, H_next[:, 0], V_next[:, 0, 0], mu, q_list

# Inspect n=4 carefully! And also test n=5, 6 with MUCH better mask sampling (especially putting zeros at leaves, since 0110 had q_4(011)=0!)
for n, B, steps in [(4, 500, 350), (5, 250, 300), (6, 80, 200)]:
    torch.manual_seed(777 + n)
    zms = []
    # Emphasize zeros ONLY at deeper levels (leaves!), since setting root/early bits to 0 just reduces dimension!
    p_zeros_leaf = torch.linspace(0.05, 0.75, B)
    for k in range(n):
        frac = p_zeros_leaf * ((k + 1) / n) ** 1.5
        zm = torch.rand((B, 1 << k)) < frac[:, None]
        if k == 0:
            zm[:, 0] = False
        zms.append(zm)
    alphas = [torch.randn((B, 1 << k), dtype=torch.float64) * 2.0 - 3.0 for k in range(n)]
    for a in alphas:
        a.requires_grad_(True)
    opt = torch.optim.Adam(alphas, lr=0.1)
    for step in range(steps):
        opt.zero_grad()
        max_p, p_vec, H0, V1, mu, _ = eval_manifold_batch(alphas, zms, n)
        loss = torch.sum(max_p + 10.0 * torch.relu(0.05 - H0)**2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        max_p, p_vec, H0, V1, mu, q_list = eval_manifold_batch(alphas, zms, n)
        ok = H0 >= 0.01
        idxs = torch.where(ok)[0]
        bi = idxs[torch.argmin(max_p[idxs])].item()
        mv = mu[bi].numpy()
        supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(1 << n) if mv[u] > 1e-3]
        print(f"n={n}: MIN max_p = {max_p[bi].item():.6f} (H0={H0[bi].item():.4f}, V1-H0={float(V1[bi]-H0[bi]):+.2e}, count<0.495={int((max_p[idxs]<0.495).sum())})", flush=True)
        print(f"   p_vec = {np.round(p_vec[bi].numpy(), 4)}", flush=True)
        if n <= 5:
            print(f"   supp = {supp}", flush=True)
        else:
            print(f"   |supp| = {len(supp)}, top8 = {sorted(supp, key=lambda x: -x[1])[:8]}", flush=True)
        # Print the q_list tree for n=4!
        if n == 4:
            for k in range(n):
                print(f"   q[{k}] = {np.round(q_list[k][bi].numpy(), 4)}", flush=True)
