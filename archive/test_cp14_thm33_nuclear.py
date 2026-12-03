import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

def thm33_exact_torch(p, n):
    """Exact differentiable computation of Theorem 33:
      Phi_33(p) = D_pi(p) + sum_{1<=j<i<=n} 2 * E[ X_j(1-X_j) * (h(max(X_i^(j), Y_i^(j))) - 0.5*(h(X_i^(j))+h(Y_i^(j)))) ]
    which equals d/d(eps)|_{eps=0+} (LB_causal(1-eps) - H(p)) <= 0 for EVERY UC family!
    Let's verify it matches finite-difference (LB(1-eps) - H)/eps to 7 digits!"""
    B, N = p.shape
    # Compute cond_p[i] of shape (B, 2^i) and prefix_prob[i] of shape (B, 2^i)
    cond_p = []
    pref_p = []
    for i in range(n):
        m = 1 << i
        pr = p.view(B, 1 << (n - 1 - i), 2, m).sum(dim=1) # (B, 2, m)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        tot = p0 + p1
        pref_p.append(tot)
        cond_p.append(p1 / torch.clamp(tot, min=1e-15))

    # Term 1: D_pi = sum_i E[D(X_i)]
    D_pi = torch.zeros(B, dtype=torch.float64)
    for i in range(n):
        D_pi = D_pi + (pref_p[i] * D_t(cond_p[i])).sum(dim=1)

    # Term 2: sum_{j=0}^{n-2} T_j
    # For each split step j:
    # Start after step j with joint distribution J_split(a_{<=j}, b_{<=j}) having mass:
    #   for each prefix u in 0..2^j-1:
    #     pair (u | 0<<j, u | 1<<j) gets mass pref_p[j][u] * X_j(u) * (1 - X_j(u))
    #     pair (u | 1<<j, u | 0<<j) gets same mass -> by symmetry of max(x,y) and (h(x)+h(y))/2,
    #     just put 2 * pref_p[j][u] * X_j(u) * (1 - X_j(u)) on (u, u | 1<<j)!
    # Then propagate forward i = j+1..n-1 with pure COMONOTONE coupling!
    T_sum = torch.zeros(B, dtype=torch.float64)
    for j in range(n - 1):
        mj = 1 << j
        m2 = 2 * mj
        # Build sparse/dense J of shape (B, m2, m2)
        J = torch.zeros((B, m2, m2), dtype=torch.float64)
        idx = torch.arange(mj)
        xj = cond_p[j] # (B, mj)
        w_split = 2.0 * pref_p[j] * xj * (1.0 - xj) # (B, mj)
        J[:, idx, idx + mj] = w_split
        for i in range(j + 1, n):
            m = 1 << i
            x = cond_p[i].unsqueeze(2) # (B, m, 1)
            y = cond_p[i].unsqueeze(1) # (B, 1, m)
            delta_h = h_t(torch.maximum(x, y)) - 0.5 * (h_t(x) + h_t(y))
            T_sum = T_sum + (J * delta_h).sum(dim=(1, 2))
            if i < n - 1:
                p11 = torch.minimum(x, y)
                p00 = 1.0 - torch.maximum(x, y)
                p10 = torch.relu(x - y)
                p01 = torch.relu(y - x)
                row0 = torch.cat([J * p00, J * p01], dim=2)
                row1 = torch.cat([J * p10, J * p11], dim=2)
                J = torch.cat([row0, row1], dim=1)
    return D_pi, T_sum, D_pi + T_sum

# First: VERIFY exact agreement with finite difference of causal_chain_lb_torch!
def causal_chain_lb_torch(p, n, theta=0.5, mode='mix'):
    """Differentiable Theorem 32: exact chain-rule LB sum_i H((A U B)_i | A_<i, B_<i)
    for causal coupling of B batches of distributions p of shape (B, 2^n)!"""
    B, N = p.shape
    # Compute cond_p[i] of shape (B, 2^i)
    cond_p = []
    for i in range(n):
        m = 1 << i
        # reshape p: bit order 0..n-1. For prefix of bits 0..i-1, bit i, suffix i+1..n-1
        # state x = pref + (bit_i << i) + (suf << (i+1))
        # reshape (B, 2^{n-1-i}, 2, 2^i) -> sum over dim 1 -> (B, 2, 2^i)
        pr = p.view(B, 1 << (n - 1 - i), 2, m).sum(dim=1) # (B, 2, m)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        tot = torch.clamp(p0 + p1, min=1e-15)
        cond_p.append(p1 / tot) # (B, m)

    J = torch.ones((B, 1, 1), dtype=torch.float64)
    lb = torch.zeros(B, dtype=torch.float64)
    for i in range(n):
        m = 1 << i
        x = cond_p[i].unsqueeze(2) # (B, m, 1)
        y = cond_p[i].unsqueeze(1) # (B, 1, m)
        if mode == 'mix':
            p11_c = torch.minimum(x, y)
            p00_c = 1.0 - torch.maximum(x, y)
            p10_c = torch.relu(x - y)
            p01_c = torch.relu(y - x)
            p11_i = x * y
            p00_i = (1.0 - x) * (1.0 - y)
            p10_i = x * (1.0 - y)
            p01_i = (1.0 - x) * y
            p00 = theta * p00_c + (1.0 - theta) * p00_i
            p10 = theta * p10_c + (1.0 - theta) * p10_i
            p01 = theta * p01_c + (1.0 - theta) * p01_i
            p11 = theta * p11_c + (1.0 - theta) * p11_i
        elif mode == 'opt':
            r_lo = torch.maximum(x, y)
            r_hi = torch.clamp(x + y, max=1.0)
            r = torch.clamp(torch.full_like(x, 0.5), min=r_lo, max=r_hi)
            p00 = 1.0 - r
            p11 = torch.relu(x + y - r)
            p10 = torch.relu(r - y)
            p01 = torch.relu(r - x)
        r_or = torch.clamp(1.0 - p00, 1e-12, 1.0 - 1e-12)
        lb = lb + (J * h_t(r_or)).sum(dim=(1, 2))
        # Build J_next of shape (B, 2m, 2m):
        # block (0,0) = a, b (bit i = 0,0); (1,0) = a|m, b; (0,1) = a, b|m; (1,1) = a|m, b|m
        row0 = torch.cat([J * p00, J * p01], dim=2) # (B, m, 2m)
        row1 = torch.cat([J * p10, J * p11], dim=2) # (B, m, 2m)
        J = torch.cat([row0, row1], dim=1) # (B, 2m, 2m)
    return lb



print("=== PART 1: VERIFY THEOREM 33 FORMULA MATCHES d/d(eps) LB(1-eps) ===", flush=True)
torch.manual_seed(7)
p_rand = torch.softmax(torch.randn((3, 16), dtype=torch.float64), dim=1)
H_r = -(p_rand * torch.log2(p_rand)).sum(dim=1)
eps = 1e-6
fd = (causal_chain_lb_torch(p_rand, 4, 1.0 - eps, 'mix') - H_r) / eps
Dp, Ts, Phi33 = thm33_exact_torch(p_rand, 4)
for b in range(3):
    print(f"  batch {b}: FD={fd[b].item():+.8f} | Exact Phi33={Phi33[b].item():+.8f} (D_pi={Dp[b].item():+.6f}, T={Ts[b].item():+.6f}) | err={abs(fd[b].item()-Phi33[b].item()):.2e}", flush=True)

# Verify Phi33 <= 0 on ALL 113 3-bit UC families x 6 perms!
import itertools
uc3 = []
for mask in range(1, 1 << 8):
    elems = [x for x in range(8) if (mask >> x) & 1]
    if len(elems) < 2: continue
    s = set(elems)
    if all((x | y) in s for x in elems for y in elems):
        uc3.append(elems)
max_phi = -9.0; worst = None
for F in uc3:
    for pi in itertools.permutations(range(3)):
        v = np.zeros(8)
        for x in F:
            y = 0
            for k, bit in enumerate(pi):
                if (x >> bit) & 1: y |= (1 << k)
            v[y] = 1.0 / len(F)
        pt = torch.tensor(v, dtype=torch.float64).unsqueeze(0)
        _, _, ph = thm33_exact_torch(pt, 3)
        if ph.item() > max_phi:
            max_phi = ph.item(); worst = (F, pi)
print(f"  All 113 3-bit UC x 6 perms: max Phi_33 = {max_phi:+.8f} (MUST be <= 0!) at {worst}", flush=True)

print("\n=== PART 2: NUCLEAR ADVERSARIAL SEARCH FOR MIN max_i p_i SUBJECT TO Phi_33 <= 0 (+ Jaw 1) ON n=2,3,4,5 ===", flush=True)
def search_thm33(n, use_jaw1=False, all_perms_sample=1, steps=600, B=96):
    N = 1 << n
    bits = torch.tensor([[(x >> b) & 1 for b in range(n)] for x in range(N)], dtype=torch.float64)
    torch.manual_seed(42)
    logits = (torch.randn((B, N), dtype=torch.float64) * 1.8).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.06)
    best_mp = 1.0; best_p = None
    # Precompute permutation index maps if all_perms_sample > 1
    perm_maps = []
    if all_perms_sample > 1:
        # Use identity + cyclic shifts + reverse
        perms = [tuple(range(n)), tuple(reversed(range(n)))]
        for s in range(1, n):
            perms.append(tuple((i + s) % n for i in range(n)))
        perms = list(dict.fromkeys(perms))[:all_perms_sample]
        for pi in perms:
            idx_map = []
            for y in range(N):
                # y has bit k = x's bit pi[k] -> x has bit pi[k] = (y>>k)&1
                x = 0
                for k, bit in enumerate(pi):
                    if (y >> k) & 1: x |= (1 << bit)
                idx_map.append(x)
            perm_maps.append(torch.tensor(idx_map, dtype=torch.long))
    else:
        perm_maps.append(torch.arange(N, dtype=torch.long))

    for step in range(steps):
        opt.zero_grad()
        p = torch.softmax(logits, dim=1)
        H = -(p * torch.log2(torch.clamp(p, min=1e-15))).sum(dim=1)
        maxp = (p @ bits).max(dim=1).values
        viol = torch.zeros(B, dtype=torch.float64)
        for pm in perm_maps:
            pp = p[:, pm]
            _, _, ph = thm33_exact_torch(pp, n)
            viol = viol + torch.relu(ph)
        if use_jaw1:
            lb0 = causal_chain_lb_torch(p, n, 0.0, 'mix')
            viol = viol + torch.relu(lb0 - H)
        loss = (maxp + 40.0 * viol + 5.0 * torch.relu(0.15 - H)).sum()
        loss.backward(); opt.step()
        if step % 150 == 149:
            with torch.no_grad():
                ok = (viol < 1e-4) & (H > 0.15)
                if ok.any():
                    cand = torch.where(ok, maxp, torch.full_like(maxp, 9.0))
                    bi = int(torch.argmin(cand).item())
                    if cand[bi].item() < best_mp:
                        best_mp = cand[bi].item()
                        best_p = p[bi].numpy().copy()
    return best_mp, best_p

for n in [2, 3, 4]:
    mp1, p1 = search_thm33(n, use_jaw1=False, all_perms_sample=1, steps=600, B=96)
    mp2, p2 = search_thm33(n, use_jaw1=True,  all_perms_sample=1, steps=600, B=96)
    mp3, p3 = search_thm33(n, use_jaw1=True,  all_perms_sample=n+1, steps=600, B=96)
    print(f"  n={n}: Thm33(1perm)={mp1:.6f} | Thm33+Jaw1(1perm)={mp2:.6f} | Thm33+Jaw1({n+1}perms)={mp3:.6f}", flush=True)
    if p1 is not None:
        nz = np.where(p1 > 0.01)[0]
        print(f"       Thm33-only wit: " + ", ".join(f"{x:0{n}b}:{p1[x]:.3f}" for x in nz), flush=True)
