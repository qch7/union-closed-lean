import math
import numpy as np
import torch
from scipy.optimize import minimize

def h_np(x):
    x = np.clip(x, 1e-15, 1.0 - 1e-15)
    return -x * np.log2(x) - (1.0 - x) * np.log2(1.0 - x)

# PART 1: Check E[g*(X, Y) - h(X)] over ALL X in [0, 1] with E[X] <= p_cap!
print("=== PART 1: inf_{E[X] <= p_cap} E[g*(X, Y) - h(X)] over ALL X in [0, 1] ===", flush=True)
xs = np.linspace(0.0, 1.0, 81)
m = len(xs)
hs = h_np(xs)
G = np.zeros((m, m))
for i in range(m):
    for j in range(m):
        x, y = xs[i], xs[j]
        if x + y < 0.5:
            g = h_np(x + y)
        elif max(x, y) <= 0.5:
            g = 1.0
        else:
            g = h_np(max(x, y))
        G[i, j] = g - 0.5 * (hs[i] + hs[j])

for p_cap in [0.49, 0.45, 0.40, 0.35]:
    best = 1e9
    best_w = None
    rng = np.random.default_rng(7)
    for _ in range(30):
        w0 = rng.dirichlet(np.ones(m))
        res = minimize(
            lambda w: w @ G @ w, w0,
            bounds=[(0, 1)] * m,
            constraints=[
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                {'type': 'ineq', 'fun': lambda w: p_cap - np.dot(w, xs)}
            ],
            method='SLSQP', options={'maxiter': 400, 'ftol': 1e-12}
        )
        if res.fun < best:
            best = res.fun; best_w = res.x
    supp = [(round(float(xs[i]), 3), round(float(best_w[i]), 4)) for i in range(m) if best_w[i] > 1e-3]
    print(f"  p_cap={p_cap:.2f}: min E[g*(X,Y)-h(X)] = {best:+.8f}, mean={np.dot(best_w, xs):.5f}, supp={supp}", flush=True)

# PART 2: Brutally hunt for ANY counterexample to V1(mu) > H(mu) with max_p < 0.5!
# Wait: what if H(mu) is SMALL? E.g., support of size 2, 3, 4, 5, 6 in {0,1}^n for n = 3, 4, 5, 6!
# Even better: test ALL 2-component, 3-component, 4-component, ..., 8-component distributions!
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
        v00 = V4[:, :, 0, :, 0]; v01 = V4[:, :, 0, :, 1]
        v10 = V4[:, :, 1, :, 0]; v11 = V4[:, :, 1, :, 1]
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

print("\n=== PART 2: Brutal search over SPARSE & WEIGHTED supports on n=3, 4, 5, 6 ===", flush=True)
rng = np.random.default_rng(2026)
for n in [3, 4, 5]:
    N = 1 << n
    idx_a = torch.arange(N, dtype=torch.long)
    bmat = torch.stack([((idx_a >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1).numpy()
    # Generate 2000 sparse random weighted distributions with max_p < 0.495!
    mus = []
    for _ in range(5000):
        k_sz = int(rng.integers(2, min(N, 12) + 1))
        chosen = rng.choice(N, size=k_sz, replace=False)
        w = rng.dirichlet(np.ones(k_sz) * rng.choice([0.3, 1.0, 5.0]))
        v = np.zeros(N); v[chosen] = w
        if (v @ bmat).max() < 0.495:
            mus.append(v)
        if len(mus) >= 1500:
            break
    mu_t = torch.tensor(np.array(mus), dtype=torch.float64)
    # Batch evaluate in chunks of 200
    min_gap = 1e9; best_idx = -1
    gaps = []
    for start in range(0, len(mus), 200):
        chunk = mu_t[start:start+200]
        with torch.no_grad():
            H0 = -torch.sum(chunk * torch.log2(torch.clamp(chunk, min=1e-15)), dim=1)
            V1 = exact_bellman_V1(chunk, n)
            g = ((V1 - H0) / torch.clamp(H0, min=1e-9)).numpy()
            gaps.append(g)
    gaps = np.concatenate(gaps)
    bi = int(np.argmin(gaps))
    v = mus[bi]
    p_v = v @ bmat
    supp = [(bin(u)[2:].zfill(n), round(float(v[u]), 4)) for u in range(N) if v[u] > 1e-3]
    print(f"  n={n} ({len(mus)} random sparse weighted dists, max_p < 0.495): min (V1-H0)/H0 = {gaps[bi]:+.6f}, max_p={p_v.max():.4f}, supp={supp[:8]}", flush=True)

# PART 3: WAIT A SECOND! Test SPECIFIC adversarial candidate:
# What about a distribution where V1 == H0 by EXACTLY constructing it from the bottom up?!
# Remember the necessary & sufficient condition for V1(mu) = H(mu):
#   At every node (k, s) with 0 < q_k(s) < 1:
#     H_{k+1}(s0) + H_{k+1}(s1) - 2 V_{k+1}(s0, s1) >= log2((1 - q_k(s)) / q_k(s))!
# Let's construct a HUGE bank of distributions where q_k(s) is chosen to SATISFY the necessary condition tightly!
# Specifically, for n=3, 4: start from leaves with q_n(s) in {0, 0.5, 1} (or >= 0.5),
# then work UPWARDS choosing q_k(s) as SMALL as allowed by the condition!
print("\n=== PART 3: Exact bottom-up tight construction of V1(mu) == H(mu) for n=2, 3, 4, 5 ===", flush=True)
def tight_bottom_up_search(n, trials=3000):
    N = 1 << n
    idx_a = np.arange(N)
    bmat = np.stack([((idx_a >> (n - 1 - k)) & 1).astype(np.float64) for k in range(n)], axis=1)
    rng = np.random.default_rng(99 + n)
    best_max_p = 1.0
    best_mu = None

    for tr in range(trials):
        # Build conditional probabilities q[k][s] from k = n-1 down to 0
        # Maintain H[k][s] (subtree entropy) and V[k][s1, s2] (subtree Bellman value)
        q_list = [None] * n
        H_next = np.zeros(N, dtype=np.float64)
        V_next = np.zeros((N, N), dtype=np.float64)

        for k in range(n - 1, -1, -1):
            K = 1 << k
            qk = np.zeros(K, dtype=np.float64)
            Hk = np.zeros(K, dtype=np.float64)
            for s in range(K):
                # Maximum allowed log2((1-q)/q) so V_k(s,s) == H_k(s):
                rhs = H_next[2*s] + H_next[2*s+1] - 2.0 * V_next[2*s, 2*s+1]
                # q_min = 1 / (1 + 2^rhs)
                q_min = 1.0 / (1.0 + 2.0 ** np.clip(rhs, -40.0, 40.0))
                # Choice: either q=0, q=1, or q in [q_min, 1) (bias heavily toward q_min and 0!)
                r = rng.random()
                if r < 0.25:
                    qk[s] = 0.0
                elif r < 0.35:
                    qk[s] = 1.0
                elif r < 0.85:
                    qk[s] = q_min
                else:
                    qk[s] = q_min + (1.0 - q_min) * rng.random() * 0.3
                Hk[s] = (0.0 if qk[s] in (0.0, 1.0) else h_np(qk[s])) + (1.0 - qk[s]) * H_next[2*s] + qk[s] * H_next[2*s+1]

            # Compute full V_k(s1, s2) matrix for k!
            Vk = np.zeros((K, K), dtype=np.float64)
            for s1 in range(K):
                x = qk[s1]
                for s2 in range(s1, K):
                    y = qk[s2]
                    v00 = V_next[2*s1, 2*s2]
                    v01 = V_next[2*s1, 2*s2+1]
                    v10 = V_next[2*s1+1, 2*s2]
                    v11 = V_next[2*s1+1, 2*s2+1]
                    dV = v00 + v11 - v01 - v10
                    t_lo = max(0.0, 1.0 - x - y)
                    t_hi = 1.0 - max(x, y)
                    t_unc = 1.0 / (1.0 + 2.0 ** np.clip(-dV, -40.0, 40.0))
                    t = min(max(t_unc, t_lo), t_hi)
                    val = (0.0 if t in (0.0, 1.0) else h_np(1.0 - t)) + t*v00 + max(0.0, 1-x-t)*v01 + max(0.0, 1-y-t)*v10 + max(0.0, t+x+y-1)*v11
                    Vk[s1, s2] = Vk[s2, s1] = val
            q_list[k] = qk
            H_next = Hk
            V_next = Vk

        # Reconstruct mu from q_list!
        if H_next[0] < 1e-4:
            continue
        mu = np.ones(1, dtype=np.float64)
        for k in range(n):
            qk = q_list[k]
            mu_new = np.empty(2 * len(mu), dtype=np.float64)
            mu_new[0::2] = mu * (1.0 - qk)
            mu_new[1::2] = mu * qk
            mu = mu_new
        p_vec = mu @ bmat
        mp = float(p_vec.max())
        if mp < best_max_p:
            best_max_p = mp
            best_mu = (mu, p_vec, H_next[0], V_next[0, 0])

    mu, p_vec, H0, V1 = best_mu
    supp = [(bin(u)[2:].zfill(n), round(float(mu[u]), 4)) for u in range(N) if mu[u] > 1e-3]
    print(f"  n={n} ({trials} exact V1==H0 trees): MIN max_p = {best_max_p:.6f} (H0={H0:.4f}, V1={V1:.4f}, diff={V1-H0:+.2e})", flush=True)
    print(f"      p_vec={np.round(p_vec, 4)}, supp={supp[:8]}", flush=True)

for n in [2, 3, 4, 5]:
    tight_bottom_up_search(n, trials=4000 if n <= 4 else 1500)
