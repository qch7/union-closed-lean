import math
import numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def exact_bellman_V1(mu, n):
    """
    mu: (B, 2^n) probability distributions on {0,1}^n
    Computes exact V_1(mu) = max_{pi causal} sum_{k=1}^n H_pi(A_k v B_k | A_{<k}, B_{<k})
    by exact backward dynamic programming!
    Returns V1: (B,)
    """
    B = mu.shape[0]
    N = 1 << n
    # Precompute conditional probabilities q_k(s) for k = 0..n-1, s in {0,1}^k
    qs = []
    for k in range(n):
        K = 1 << k
        rem = N // (2 * K)
        m_k1 = mu.view(B, 2 * K, rem).sum(dim=2).view(B, K, 2)
        m_k = m_k1.sum(dim=2)
        denom = torch.where(m_k > 1e-15, m_k, torch.ones_like(m_k))
        q = m_k1[:, :, 1] / denom
        qs.append(q) # (B, 2^k)

    # Backward DP: V has shape (B, 2^k, 2^k)
    V = torch.zeros((B, N, N), dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        # Reshape V_{k+1} from (B, 2K, 2K) to (B, K, 2, K, 2)
        V4 = V.view(B, K, 2, K, 2)
        v00 = V4[:, :, 0, :, 0]
        v01 = V4[:, :, 0, :, 1]
        v10 = V4[:, :, 1, :, 0]
        v11 = V4[:, :, 1, :, 1]
        dV = v00 + v11 - v01 - v10  # (B, K, K)

        q = qs[k] # (B, K)
        x = q[:, :, None].expand(B, K, K)
        y = q[:, None, :].expand(B, K, K)

        t_lo = torch.clamp(1.0 - x - y, min=0.0)
        t_hi = 1.0 - torch.maximum(x, y)
        # Unconstrained maximizer of h(1-t) + dV * t is t = 1 / (1 + 2^{-dV}) = sigmoid(dV * ln 2)
        t_unc = torch.sigmoid(dV * math.log(2.0))
        t = torch.minimum(torch.maximum(t_unc, t_lo), t_hi)

        a00 = t
        a01 = torch.clamp((1.0 - x) - t, min=0.0)
        a10 = torch.clamp((1.0 - y) - t, min=0.0)
        a11 = torch.clamp(t + x + y - 1.0, min=0.0)

        V = h_bin_t(1.0 - t) + a00 * v00 + a01 * v01 + a10 * v10 + a11 * v11

    return V[:, 0, 0]

def test_minimax_bellman(n, R=60, steps=400):
    N = 1 << n
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1) # (N, n)

    torch.manual_seed(123 + n)
    logits = torch.randn((R, N), dtype=torch.float64) * 1.5
    # Also seed some structured distributions (uniform-like, Moffat-like, sparse)
    logits[0:10] *= 3.0
    logits.requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.08)

    for step in range(steps):
        opt.zero_grad()
        mu = torch.softmax(logits, dim=1)
        H0 = -torch.sum(mu * torch.log2(torch.clamp(mu, min=1e-15)), dim=1)
        V1 = exact_bellman_V1(mu, n)
        p_vec = torch.matmul(mu, bmat)
        max_p = torch.max(p_vec, dim=1).values
        # Minimize max_p subject to V1 - H0 <= 0 and H0 >= 0.05
        gap = (V1 - H0) / torch.clamp(H0, min=0.05)
        w = 50.0 if step < 120 else (500.0 if step < 260 else 5000.0)
        loss = torch.sum(max_p + w * torch.relu(gap + 1e-5)**2 + 50.0 * torch.relu(0.05 - H0)**2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mu = torch.softmax(logits, dim=1)
        H0 = -torch.sum(mu * torch.log2(torch.clamp(mu, min=1e-15)), dim=1)
        V1 = exact_bellman_V1(mu, n)
        p_vec = torch.matmul(mu, bmat)
        max_p = torch.max(p_vec, dim=1).values
        gap = (V1 - H0) / torch.clamp(H0, min=1e-9)

        # Print best feasible (gap <= 1e-4) and smallest gap overall
        feas = (gap <= 1e-4) & (H0 >= 0.05)
        if feas.any():
            idxs = torch.where(feas)[0]
            best_i = idxs[torch.argmin(max_p[idxs])].item()
            mv = mu[best_i].numpy()
            supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(N) if mv[u] > 5e-3]
            print(f"n={n}: FOUND V1<=H0! min max_p = {max_p[best_i].item():.6f}, H0={H0[best_i].item():.4f}, V1={V1[best_i].item():.4f}, gap={gap[best_i].item():+.6f}")
            print(f"       p_vec={np.round(p_vec[best_i].numpy(), 4)}, supp={supp[:10]}")
        else:
            best_i = torch.argmin(gap).item()
            print(f"n={n}: NO counterexample with V1<=H0! min gap={gap[best_i].item():+.6f} at max_p={max_p[best_i].item():.6f}, H0={H0[best_i].item():.4f}")

print("=== EXACT BELLMAN OPTIMAL CAUSAL COUPLING V1(mu) vs H(mu) ===", flush=True)
for n in [1, 2, 3, 4, 5]:
    test_minimax_bellman(n, R=60 if n <= 4 else 30, steps=400 if n <= 4 else 250)
