import math
import numpy as np
import torch

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

# Exact pairwise V(nu_a, nu_b) for a batch of (B, K, 2^m) distributions!
def batch_pairwise_V(mu_leaves, m):
    # mu_leaves: (B, L, 2^m)
    B, L, N = mu_leaves.shape
    # Extract conditional qs for each leaf: qs[k] has shape (B, L, 2^k)
    qs = []
    for k in range(m):
        K = 1 << k; rem = N // (2 * K)
        m_k1 = mu_leaves.view(B, L, 2 * K, rem).sum(dim=3).view(B, L, K, 2)
        m_k = m_k1.sum(dim=3)
        q = m_k1[:, :, :, 1] / torch.where(m_k > 1e-12, m_k, torch.ones_like(m_k))
        qs.append(q)

    # V has shape (B, L, L, 2^k, 2^k) -> flatten (B, L*L, 2^k, 2^k)
    V = torch.zeros((B, L, L, N, N), dtype=torch.float64)
    for k in range(m - 1, -1, -1):
        K = 1 << k
        V4 = V.view(B, L, L, K, 2, K, 2)
        v00 = V4[:, :, :, :, 0, :, 0]; v01 = V4[:, :, :, :, 0, :, 1]
        v10 = V4[:, :, :, :, 1, :, 0]; v11 = V4[:, :, :, :, 1, :, 1]
        dV = v00 + v11 - v01 - v10
        qk = qs[k] # (B, L, K)
        x = qk[:, :, None, :, None].expand(B, L, L, K, K)
        y = qk[:, None, :, None, :].expand(B, L, L, K, K)
        t_lo = torch.clamp(1.0 - x - y, min=0.0)
        t_hi = 1.0 - torch.maximum(x, y)
        t_unc = torch.sigmoid(dV * math.log(2.0))
        t = torch.minimum(torch.maximum(t_unc, t_lo), t_hi)
        a00 = t
        a01 = torch.clamp((1.0 - x) - t, min=0.0)
        a10 = torch.clamp((1.0 - y) - t, min=0.0)
        a11 = torch.clamp(t + x + y - 1.0, min=0.0)
        V = torch.where((t < 1e-12) | (t > 1.0 - 1e-12), torch.zeros_like(t), h_t(1.0 - t)) \
            + a00 * v00 + a01 * v01 + a10 * v10 + a11 * v11
    return V[:, :, :, 0, 0] # (B, L, L)

# Exact M -> inf prefix Bellman evaluator for depth-d prefix tree over L = 2^d leaves (each m-bit V==H)!
def eval_depth_d_minf(V_leaf, H_leaf, p_leaf, q_pref_list, d):
    """
    V_leaf: (B, L, L), H_leaf: (B, L), p_leaf: (B, L, m)
    q_pref_list[k]: (B, 2^k) prefix split probs for k=0..d-1
    In the M -> inf limit, at every prefix node (k, s), the Bellman step is LINEAR in t (since h(1-t) is O(1) vs O(M)!):
      V_k(s1, s2) = max_{t in [t_lo, t_hi]} (t v00 + (1-x-t) v01 + (1-y-t) v10 + (t+x+y-1) v11)
    And V1 == H0 requires Delta_k(s) = H_{k+1}(2s) + H_{k+1}(2s+1) - 2 V_{k+1}(2s, 2s+1) >= 0 at EVERY node with 0 < q < 1!
    """
    B = H_leaf.shape[0]
    Hn = H_leaf
    Vn = V_leaf
    deltas = []
    for k in range(d - 1, -1, -1):
        K = 1 << k
        qk = q_pref_list[k] # (B, K)
        H0 = Hn[:, 0::2]; H1 = Hn[:, 1::2]
        idx_s = torch.arange(K, dtype=torch.long)
        V01 = Vn[:, 2*idx_s, 2*idx_s+1]
        deltas.append(H0 + H1 - 2.0 * V01) # (B, K)
        Hk = (1.0 - qk) * H0 + qk * H1

        V4 = Vn.view(B, K, 2, K, 2)
        v00 = V4[:, :, 0, :, 0]; v01 = V4[:, :, 0, :, 1]
        v10 = V4[:, :, 1, :, 0]; v11 = V4[:, :, 1, :, 1]
        x = qk[:, :, None].expand(B, K, K)
        y = qk[:, None, :].expand(B, K, K)
        t_lo = torch.clamp(1.0 - x - y, min=0.0)
        t_hi = 1.0 - torch.maximum(x, y)
        val_lo = t_lo*v00 + torch.clamp(1-x-t_lo,min=0)*v01 + torch.clamp(1-y-t_lo,min=0)*v10 + torch.clamp(t_lo+x+y-1,min=0)*v11
        val_hi = t_hi*v00 + torch.clamp(1-x-t_hi,min=0)*v01 + torch.clamp(1-y-t_hi,min=0)*v10 + torch.clamp(t_hi+x+y-1,min=0)*v11
        Vn = torch.maximum(val_lo, val_hi)
        Hn = Hk

    # Compute leaf weights and prefix marginals!
    w = torch.ones((B, 1), dtype=torch.float64)
    p_pref = []
    for k in range(d):
        qk = q_pref_list[k]
        p_pref.append(torch.sum(w * qk, dim=1))
        w = torch.stack([w * (1.0 - qk), w * qk], dim=2).reshape(B, 2 * w.shape[1])
    p_pref = torch.stack(p_pref, dim=1) # (B, d)
    p_blocks = torch.sum(w[:, :, None] * p_leaf, dim=1) # (B, m)
    all_p = torch.cat([p_pref, p_blocks], dim=1)
    max_p = torch.max(all_p, dim=1).values
    min_delta = torch.min(torch.cat(deltas, dim=1), dim=1).values
    return max_p, min_delta, all_p, deltas

# Build a clean generator of valid m-bit V==H manifold leaves
def build_mbit_leaves(alpha_l, zm_l, m):
    # alpha_l[k]: (B, L, 2^k)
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
        t_lo = torch.clamp(1.0 - x - y, min=0.0)
        t_hi = 1.0 - torch.maximum(x, y)
        t = torch.minimum(torch.maximum(torch.sigmoid(dV * math.log(2.0)), t_lo), t_hi)
        Vk = torch.where((t < 1e-12) | (t > 1.0 - 1e-12), torch.zeros_like(t), h_t(1.0 - t)) \
             + t*v00 + torch.clamp(1-x-t,min=0)*v01 + torch.clamp(1-y-t,min=0)*v10 + torch.clamp(t+x+y-1,min=0)*v11
        Hn = Hk; Vn = Vk

    mu = torch.ones((B, L, 1), dtype=torch.float64)
    for k in range(m):
        qk = q_list[k]
        mu = torch.stack([mu*(1-qk), mu*qk], dim=3).reshape(B, L, 2*mu.shape[2])
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (m - 1 - k)) & 1).to(torch.float64) for k in range(m)], dim=1)
    p_leaf = torch.matmul(mu, bmat) # (B, L, m)
    return mu, Hn[:, :, 0], p_leaf

for (d, m, B, steps) in [(3, 2, 200, 350), (2, 3, 120, 300), (3, 3, 60, 220)]:
    L = 1 << d
    torch.manual_seed(500 + 10*d + m)
    zm_l = [torch.rand((B, L, 1 << k)) < (0.35 if k == m-1 else 0.15) for k in range(m)]
    alpha_l = [torch.randn((B, L, 1 << k), dtype=torch.float64, requires_grad=True) for k in range(m)]
    a_pref = [torch.randn((B, 1 << k), dtype=torch.float64, requires_grad=True) for k in range(d)]
    opt = torch.optim.Adam(alpha_l + a_pref, lr=0.08)

    for step in range(steps):
        opt.zero_grad()
        mu_l, H_l, p_l = build_mbit_leaves(alpha_l, zm_l, m)
        V_l = batch_pairwise_V(mu_l, m)
        q_pref = [torch.sigmoid(a) for a in a_pref]
        max_p, min_d, all_p, deltas = eval_depth_d_minf(V_l, H_l, p_l, q_pref, d)
        pen = sum(torch.sum(torch.relu(-dl + 1e-4)**2) for dl in deltas)
        w_pen = 50.0 if step < steps // 3 else 4000.0
        loss = torch.sum(max_p) + w_pen * pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        mu_l, H_l, p_l = build_mbit_leaves(alpha_l, zm_l, m)
        V_l = batch_pairwise_V(mu_l, m)
        q_pref = [torch.sigmoid(a) for a in a_pref]
        max_p, min_d, all_p, deltas = eval_depth_d_minf(V_l, H_l, p_l, q_pref, d)
        ok = min_d >= -1e-4
        if ok.any():
            idxs = torch.where(ok)[0]
            bi = idxs[torch.argmin(max_p[idxs])].item()
            print(f"depth d={d} (L={L} leaves), m={m}-bit blocks: MIN max_p = {max_p[bi].item():.6f}, min_Delta = {min_d[bi].item():+.5f}, all_p = {np.round(all_p[bi].numpy(), 4)}", flush=True)
        else:
            print(f"depth d={d}, m={m}: no feasible found (best min_d={min_d.max().item():+.4f})", flush=True)
