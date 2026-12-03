import math
import numpy as np
import torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def eval_manifold_batch(alpha_list, zero_mask_list, n):
    """
    Constructs a batch of B distributions guaranteed to satisfy V1(mu) == H(mu) EXACTLY!
    alpha_list[k]: (B, 2^k) raw unconstrained params
    zero_mask_list[k]: (B, 2^k) bool mask; True means q_k(s) = 0, False means q_k(s) in [q_min, 1]
    Returns (max_p, p_vec, H0, V1, mu)
    """
    B = alpha_list[0].shape[0]
    N = 1 << n
    H_next = torch.zeros((B, N), dtype=torch.float64)
    V_next = torch.zeros((B, N, N), dtype=torch.float64)
    q_list = [None] * n

    for k in range(n - 1, -1, -1):
        K = 1 << k
        H0_c = H_next[:, 0::2] # (B, K)
        H1_c = H_next[:, 1::2] # (B, K)
        # V_next[b, 2s, 2s+1]
        idx_s = torch.arange(K, dtype=torch.long)
        V01_c = V_next[:, 2 * idx_s, 2 * idx_s + 1] # (B, K)
        rhs = H0_c + H1_c - 2.0 * V01_c
        q_min = torch.sigmoid(-rhs * math.log(2.0)) # 1 / (1 + 2^rhs)

        # Continuous q in [q_min, 1]:
        # Allow approaching 1 as well as q_min tightly!
        u = torch.sigmoid(alpha_list[k]) # (B, K) in (0, 1)
        q_pos = q_min + (1.0 - q_min) * u
        zm = zero_mask_list[k]
        qk = torch.where(zm, torch.zeros_like(q_pos), q_pos)
        q_list[k] = qk

        # Subtree entropy H_k(s)
        hk_bit = torch.where(zm | (qk > 1.0 - 1e-12), torch.zeros_like(qk), h_t(qk))
        Hk = hk_bit + (1.0 - qk) * H0_c + qk * H1_c

        # Full V_k(s1, s2)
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

    # Reconstruct mu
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
    return max_p, p_vec, H_next[:, 0], V_next[:, 0, 0], mu

# 1. EXHAUSTIVE over ALL 2^7 = 128 zero-masks for n=3!
print("=== EXHAUSTIVE MANIFOLD SEARCH (V1 == H0 EXACTLY) FOR n = 3 (all 128 zero-masks x 3 seeds) ===", flush=True)
n = 3
B = 128 * 3
zms = [torch.zeros((B, 1 << k), dtype=torch.bool) for k in range(n)]
for mask in range(128):
    bit_pos = 0
    for k in range(n):
        for s in range(1 << k):
            val = bool((mask >> bit_pos) & 1)
            for rep in range(3):
                zms[k][mask * 3 + rep, s] = val
            bit_pos += 1

torch.manual_seed(42)
alphas = [torch.randn((B, 1 << k), dtype=torch.float64) * 2.0 - 2.0 for k in range(n)]
for a in alphas:
    a.requires_grad_(True)
opt = torch.optim.Adam(alphas, lr=0.1)

for step in range(250):
    opt.zero_grad()
    max_p, p_vec, H0, V1, mu = eval_manifold_batch(alphas, zms, n)
    # Only count non-trivial H0 >= 0.01
    loss = torch.sum(max_p + 10.0 * torch.relu(0.05 - H0)**2)
    loss.backward()
    opt.step()

with torch.no_grad():
    max_p, p_vec, H0, V1, mu = eval_manifold_batch(alphas, zms, n)
    ok = H0 >= 0.01
    idxs = torch.where(ok)[0]
    bi = idxs[torch.argmin(max_p[idxs])].item()
    mv = mu[bi].numpy()
    supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(1 << n) if mv[u] > 1e-3]
    print(f"  n=3 EXHAUSTIVE: MIN max_p = {max_p[bi].item():.8f} (H0={H0[bi].item():.4f}, V1-H0={float(V1[bi]-H0[bi]):+.2e})", flush=True)
    print(f"      p_vec={np.round(p_vec[bi].numpy(), 5)}, supp={supp}", flush=True)
    # Check count < 0.4999
    print(f"      count with max_p < 0.4999 (and H0 >= 0.01): {int((max_p[idxs] < 0.4999).sum())}", flush=True)

# 2. HEAVY MANIFOLD SEARCH for n = 4 and n = 5 (with diverse random zero-masks + gradient descent!)
for n, B, steps in [(4, 300, 300), (5, 160, 220)]:
    torch.manual_seed(100 + n)
    zms = []
    # Vary sparsity p_zero across the batch from 0.0 to 0.7!
    p_zeros = torch.linspace(0.0, 0.7, B)
    for k in range(n):
        r = torch.rand((B, 1 << k))
        zm = r < p_zeros[:, None]
        if k == 0:
            zm[:, 0] = False # never kill root bit to 0 unless... actually allow some to be 0 too
            zm[:B//4, 0] = False
        zms.append(zm)
    alphas = [torch.randn((B, 1 << k), dtype=torch.float64) * 2.5 - 2.0 for k in range(n)]
    for a in alphas:
        a.requires_grad_(True)
    opt = torch.optim.Adam(alphas, lr=0.1)
    for step in range(steps):
        opt.zero_grad()
        max_p, p_vec, H0, V1, mu = eval_manifold_batch(alphas, zms, n)
        loss = torch.sum(max_p + 10.0 * torch.relu(0.05 - H0)**2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        max_p, p_vec, H0, V1, mu = eval_manifold_batch(alphas, zms, n)
        ok = H0 >= 0.01
        idxs = torch.where(ok)[0]
        bi = idxs[torch.argmin(max_p[idxs])].item()
        mv = mu[bi].numpy()
        supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(1 << n) if mv[u] > 1e-3]
        print(f"  n={n} (B={B} masks + Adam): MIN max_p = {max_p[bi].item():.8f} (H0={H0[bi].item():.4f}, V1-H0={float(V1[bi]-H0[bi]):+.2e})", flush=True)
        print(f"      p_vec={np.round(p_vec[bi].numpy(), 5)}, supp={supp[:8]}", flush=True)
        print(f"      count with max_p < 0.4999 (and H0 >= 0.01): {int((max_p[idxs] < 0.4999).sum())}", flush=True)
