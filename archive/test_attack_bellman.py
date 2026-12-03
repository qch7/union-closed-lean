import math
import numpy as np
import torch

def h_bin_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc)

def exact_bellman_V1(mu, n):
    B = mu.shape[0]
    N = 1 << n
    qs = []
    for k in range(n):
        K = 1 << k
        rem = N // (2 * K)
        m_k1 = mu.view(B, 2 * K, rem).sum(dim=2).view(B, K, 2)
        m_k = m_k1.sum(dim=2)
        denom = torch.where(m_k > 1e-15, m_k, torch.ones_like(m_k))
        q = m_k1[:, :, 1] / denom
        qs.append(q)

    V = torch.zeros((B, N, N), dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        V4 = V.view(B, K, 2, K, 2)
        v00 = V4[:, :, 0, :, 0]
        v01 = V4[:, :, 0, :, 1]
        v10 = V4[:, :, 1, :, 0]
        v11 = V4[:, :, 1, :, 1]
        dV = v00 + v11 - v01 - v10

        q = qs[k]
        x = q[:, :, None].expand(B, K, K)
        y = q[:, None, :].expand(B, K, K)

        t_lo = torch.clamp(1.0 - x - y, min=0.0)
        t_hi = 1.0 - torch.maximum(x, y)
        t_unc = torch.sigmoid(dV * math.log(2.0))
        t = torch.minimum(torch.maximum(t_unc, t_lo), t_hi)

        a00 = t
        a01 = torch.clamp((1.0 - x) - t, min=0.0)
        a10 = torch.clamp((1.0 - y) - t, min=0.0)
        a11 = torch.clamp(t + x + y - 1.0, min=0.0)

        V = h_bin_t(1.0 - t) + a00 * v00 + a01 * v01 + a10 * v10 + a11 * v11

    return V[:, 0, 0]

# TEST 1: For fixed max_p <= p_cap, directly minimize (V1(mu) - H(mu)) / H(mu)!
# NOTE: Use sparse + dense random initializations, and include exact support-sparse seeds (e.g. uniform on subsets of {0,1}^n)!
print("=== ATTACK 1: Directly minimize (V1 - H0)/H0 subject to max_p <= p_cap ===", flush=True)
for n in [2, 3, 4, 5]:
    N = 1 << n
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    for p_cap in [0.49, 0.45, 0.40]:
        R = 80 if n <= 4 else 40
        torch.manual_seed(1000 + 10 * n + int(p_cap * 100))
        logits = torch.randn((R, N), dtype=torch.float64) * 2.0
        # Make half of them sparse (many -10 logits) so boundary supports are explored!
        mask = torch.rand((R // 2, N)) < 0.5
        logits[:R // 2][mask] = -12.0
        logits.requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.08)

        for step in range(400 if n <= 4 else 250):
            opt.zero_grad()
            mu = torch.softmax(logits, dim=1)
            H0 = -torch.sum(mu * torch.log2(torch.clamp(mu, min=1e-15)), dim=1)
            V1 = exact_bellman_V1(mu, n)
            max_p = torch.max(torch.matmul(mu, bmat), dim=1).values
            gap = (V1 - H0) / torch.clamp(H0, min=0.05)
            w_p = 50.0 if step < 100 else (500.0 if step < 250 else 5000.0)
            loss = torch.sum(gap + w_p * torch.relu(max_p - p_cap)**2 + 100.0 * torch.relu(0.05 - H0)**2)
            loss.backward()
            opt.step()

        with torch.no_grad():
            mu = torch.softmax(logits, dim=1)
            H0 = -torch.sum(mu * torch.log2(torch.clamp(mu, min=1e-15)), dim=1)
            V1 = exact_bellman_V1(mu, n)
            p_vec = torch.matmul(mu, bmat)
            max_p = torch.max(p_vec, dim=1).values
            gap = (V1 - H0) / torch.clamp(H0, min=1e-9)
            feas = (max_p <= p_cap + 1e-3) & (H0 >= 0.05)
            if feas.any():
                idxs = torch.where(feas)[0]
                bi = idxs[torch.argmin(gap[idxs])].item()
                mv = mu[bi].numpy()
                supp = [(bin(u)[2:].zfill(n), round(float(mv[u]), 4)) for u in range(N) if mv[u] > 5e-3]
                print(f"  n={n}, p_cap={p_cap:.2f}: min (V1-H0)/H0 = {gap[bi].item():+.6f} (V1-H0={float(V1[bi]-H0[bi]):+.6f}, H0={H0[bi].item():.4f}, max_p={max_p[bi].item():.5f})")
                if gap[bi].item() < 0.02:
                    print(f"      p_vec={np.round(p_vec[bi].numpy(), 4)}, supp={supp[:8]}")

# TEST 2: Exhaustive check over ALL subsets S subset {0,1}^n (uniform mu = Unif(S)) for n = 3 (all 255) and 2000 random subsets for n = 4!
print("\n=== ATTACK 2: Exhaustive / Random Uniform Subsets mu = Unif(S) ===", flush=True)
for n in [2, 3]:
    N = 1 << n
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    mus = []
    for mask in range(1, 1 << N):
        if bin(mask).count('1') < 2:
            continue
        vec = torch.tensor([(mask >> u) & 1 for u in range(N)], dtype=torch.float64)
        vec = vec / vec.sum()
        mus.append(vec)
    mu = torch.stack(mus, dim=0)
    with torch.no_grad():
        H0 = -torch.sum(mu * torch.log2(torch.clamp(mu, min=1e-15)), dim=1)
        V1 = exact_bellman_V1(mu, n)
        max_p = torch.max(torch.matmul(mu, bmat), dim=1).values
        gap = (V1 - H0) / H0
        sub50 = max_p < 0.499999
        if sub50.any():
            bi = torch.where(sub50)[0][torch.argmin(gap[sub50])].item()
            mv = mu[bi].numpy()
            supp = [bin(u)[2:].zfill(n) for u in range(N) if mv[u] > 1e-6]
            print(f"  n={n} (ALL {len(mus)} uniform subsets): min gap among max_p < 0.5 is {gap[bi].item():+.6f} at max_p={max_p[bi].item():.4f}, supp={supp}")
            # Also check how many have gap <= 1e-6 AND max_p < 0.5
            zero_sub50 = (gap <= 1e-6) & sub50
            print(f"      count with V1<=H0 and max_p<0.5: {int(zero_sub50.sum())}")
            # Also print all with V1 == H0 and min max_p
            eq = (gap <= 1e-6)
            print(f"      among ALL with V1==H0 (count={int(eq.sum())}), min max_p = {max_p[eq].min().item():.6f}")

# TEST 3: Check SPECIFIC tricky n=4, 5 subsets (e.g. non-UC families with max_p < 0.5, union-closed families with max_p = 0.5, etc.)
# Specifically, test k-subsets of {0,1}^4 of size 2..10 that have max_p < 0.5 (5000 random samples)!
n = 4; N = 16
idx_a = torch.arange(N, dtype=torch.long)
bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
rng = np.random.default_rng(7)
mus = []
for _ in range(4000):
    k_sz = rng.integers(2, 14)
    chosen = rng.choice(N, size=k_sz, replace=False)
    v = np.zeros(N); v[chosen] = 1.0 / k_sz
    if (v @ bmat.numpy()).max() < 0.499999:
        mus.append(v)
mu = torch.tensor(np.array(mus), dtype=torch.float64)
with torch.no_grad():
    H0 = -torch.sum(mu * torch.log2(torch.clamp(mu, min=1e-15)), dim=1)
    V1 = exact_bellman_V1(mu, n)
    max_p = torch.max(torch.matmul(mu, bmat), dim=1).values
    gap = (V1 - H0) / H0
    bi = torch.argmin(gap).item()
    mv = mu[bi].numpy()
    supp = [bin(u)[2:].zfill(n) for u in range(N) if mv[u] > 1e-6]
    print(f"  n=4 ({len(mus)} random uniform subsets with max_p < 0.5): min gap = {gap[bi].item():+.6f} at max_p={max_p[bi].item():.4f}, supp={supp}")
    print(f"      count with gap <= 1e-6: {int((gap <= 1e-6).sum())}")
