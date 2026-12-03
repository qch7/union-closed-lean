import math, numpy as np, torch

torch.set_num_threads(4)
phi = (1.0 + math.sqrt(5.0)) / 2.0
c0 = (3.0 - math.sqrt(5.0)) / 2.0

def h_s(x):
    if x <= 1e-15 or x >= 1.0 - 1e-15: return 0.0
    return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

def eval_weighted_S(probs, n, t_val=1.0):
    """Exact evaluation of w_i = H(A_i|A_<i), theta_i = 1 - exp(-t * w_i),
    H(mu), H(Z_0), H(Z_t), E_S[H(Z_S)], I_full, I_thm27, RHS_thm28."""
    N = 1 << n
    states = np.arange(N)
    nz = probs > 1e-15
    st = states[nz]; pr = probs[nz]
    H_mu = float(-np.sum(pr * np.log2(pr)))

    # 1. Compute w_i = H(A_i | A_<i)
    w = np.zeros(n)
    for i in range(n):
        mask_lt = (1 << i) - 1
        keys = st & mask_lt
        for u in np.unique(keys):
            idx = np.where(keys == u)[0]
            pu = pr[idx]; Pu = pu.sum()
            q = pu[((st[idx] >> i) & 1) == 1].sum() / Pu
            w[i] += Pu * h_s(q)
    thetas = 1.0 - np.exp(-t_val * w)

    # 2. Z_0
    z0 = np.zeros(N)
    for i in range(len(st)):
        for j in range(len(st)):
            z0[st[i] | st[j]] += pr[i] * pr[j]
    H_Z0 = float(-np.sum(z0[z0 > 1e-15] * np.log2(z0[z0 > 1e-15])))

    # 3. Z_t with independent S_i ~ Bern(theta_i)
    E_HZS = 0.0
    Z_dist = np.zeros(N)
    for S in range(N):
        wS = 1.0
        for i in range(n):
            wS *= thetas[i] if ((S >> i) & 1) else (1.0 - thetas[i])
        if wS <= 1e-15: continue
        keys = st & S
        z_S = np.zeros(N)
        for k in np.unique(keys):
            idx = np.where(keys == k)[0]
            pk = pr[idx]; denom = pk.sum()
            for ii in idx:
                for jj in idx:
                    z_S[st[ii] | st[jj]] += pr[ii] * pr[jj] / denom
        E_HZS += wS * float(-np.sum(z_S[z_S > 1e-15] * np.log2(z_S[z_S > 1e-15])))
        Z_dist += wS * z_S
    H_Zt = float(-np.sum(Z_dist[Z_dist > 1e-15] * np.log2(Z_dist[Z_dist > 1e-15])))
    I_full = H_Zt - E_HZS

    # 4. Theorem 27 LHS with weighted thetas
    I_27 = 0.0
    for i in range(n):
        ti = thetas[i]
        if ti <= 1e-12 or ti >= 1.0 - 1e-12: continue
        n_gt = n - 1 - i
        for S_lt in range(1 << i):
            w_lt = 1.0
            for j in range(i):
                w_lt *= thetas[j] if ((S_lt >> j) & 1) else (1.0 - thetas[j])
            if w_lt <= 1e-15: continue
            keys_lt = st & S_lt
            for u in np.unique(keys_lt):
                idx_u = np.where(keys_lt == u)[0]
                pu = pr[idx_u]; P_u = pu.sum()
                p_iu = pu[((st[idx_u] >> i) & 1) == 1].sum() / P_u
                if p_iu <= 1e-12 or p_iu >= 1.0 - 1e-12: continue
                r_iu = 0.0
                for s_gt in range(1 << n_gt):
                    w_gt = 1.0
                    for j in range(n_gt):
                        w_gt *= thetas[i + 1 + j] if ((s_gt >> j) & 1) else (1.0 - thetas[i + 1 + j])
                    if w_gt <= 1e-15: continue
                    S_gt = s_gt << (i + 1)
                    keys_gt = st[idx_u] & S_gt
                    for v in np.unique(keys_gt):
                        idx_v = idx_u[keys_gt == v]
                        pv = pr[idx_v]; P_v = pv.sum()
                        q_v = pv[((st[idx_v] >> i) & 1) == 1].sum() / P_v
                        r_iu += w_gt * (P_v / P_u) * (2.0 * q_v - q_v * q_v)
                I_27 += w_lt * P_u * (h_s(ti * p_iu + (1.0 - ti) * r_iu) - ti * h_s(p_iu) - (1.0 - ti) * h_s(r_iu))
    return H_mu, H_Z0, H_Zt, E_HZS, I_full, I_27, w, thetas

print("=== TEST 1A: DUPLICATION INVARIANCE OF ENTROPY-WEIGHTED S(t) (t=0.7) ===", flush=True)
# Base: 2-bit Moffat-like distribution (q=0.35, lam=0.05)
base = np.zeros(4)
q, lam = 0.35, 0.05
for x in range(4):
    w_bits = bin(x).count("1")
    base[x] = (1 - lam) * (q**w_bits) * ((1 - q)**(2 - w_bits))
base[3] += lam

# Duplicate bit 0 twice and bit 1 three times -> 5-bit distribution!
dup5 = np.zeros(32)
for x in range(4):
    b0 = x & 1; b1 = (x >> 1) & 1
    y = (b0) | (b0 << 1) | (b1 << 2) | (b1 << 3) | (b1 << 4)
    dup5[y] = base[x]

# Almost-duplicate with noise delta=0.01 on copies!
adup5 = np.zeros(32)
delta = 0.01
for x in range(4):
    b0 = x & 1; b1 = (x >> 1) & 1
    for c0 in [0, 1]:
        p_c0 = (1 - delta) if c0 == b0 else delta
        for c1 in [0, 1]:
            p_c1 = (1 - delta) if c1 == b1 else delta
            for c2 in [0, 1]:
                p_c2 = (1 - delta) if c2 == b1 else delta
                y = b0 | (c0 << 1) | (b1 << 2) | (c1 << 3) | (c2 << 4)
                adup5[y] += base[x] * p_c0 * p_c1 * p_c2

for name, dist, n in [("Base 2-bit Moffat", base, 2), ("Exact-dup 5-bit (2+3)", dup5, 5), ("Almost-dup 5-bit (delta=0.01)", adup5, 5)]:
    H_mu, H_Z0, H_Zt, E_HZS, I_full, I_27, w, th = eval_weighted_S(dist, n, t_val=0.7)
    print(f"  {name:30s}: H={H_mu:.5f} | H(Z0)-H={H_Z0-H_mu:+.5f} | H(Zt)-H={H_Zt-H_mu:+.5f} | I_full={I_full:.5f} | I_27={I_27:.5f} | th={np.round(th,3)}", flush=True)

print("\n=== TEST 1B: ADVERSARIAL PYTORCH SEARCH FOR MIN max_i p_i ON n=3,4 SUBJECT TO H(Z0)<=H AND H(Zt)<=H ===", flush=True)
# Differentiable evaluation in PyTorch for n=3 and n=4!
def search_min_maxp(n, t_list, steps=600, B=64):
    N = 1 << n
    # Precompute OR table: or_idx[i, j] = i | j
    or_idx = torch.tensor([[i | j for j in range(N)] for i in range(N)], dtype=torch.long)
    bits = torch.tensor([[(x >> b) & 1 for b in range(n)] for x in range(N)], dtype=torch.float64) # (N, n)

    # Precompute masks for each S
    S_masks = torch.tensor([[x & S for x in range(N)] for S in range(N)], dtype=torch.long) # (N, N)

    torch.manual_seed(123)
    logits = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.06)

    best_mp = 1.0; best_p = None
    for step in range(steps):
        opt.zero_grad()
        p = torch.softmax(logits, dim=1) # (B, N)
        H = -(p * torch.log2(torch.clamp(p, min=1e-15))).sum(dim=1) # (B,)
        # Marginals p_i: (B, n)
        marg = p @ bits # (B, n)
        maxp = marg.max(dim=1).values # (B,)

        # Z_0 distribution:
        # z0[b, k] = sum_{i|j=k} p[b,i]*p[b,j]
        pp = p.unsqueeze(2) * p.unsqueeze(1) # (B, N, N)
        z0 = torch.zeros((B, N), dtype=torch.float64)
        z0.scatter_add_(1, or_idx.view(1, -1).expand(B, -1), pp.view(B, -1))
        H_Z0 = -(z0 * torch.log2(torch.clamp(z0, min=1e-15))).sum(dim=1)

        # Compute w_i = H(A_i | A_<i)
        w_list = []
        for i in range(n):
            mask_lt = (1 << i) - 1
            wi = torch.zeros(B, dtype=torch.float64)
            for u in range(1 << i):
                # states with x & mask_lt == u
                idx_u = [x for x in range(N) if (x & mask_lt) == u]
                idx_u1 = [x for x in idx_u if ((x >> i) & 1) == 1]
                Pu = p[:, idx_u].sum(dim=1)
                P1 = p[:, idx_u1].sum(dim=1)
                q = torch.clamp(P1 / torch.clamp(Pu, min=1e-15), 1e-12, 1.0 - 1e-12)
                hq = -(q * torch.log2(q) + (1.0 - q) * torch.log2(1.0 - q))
                wi = wi + Pu * hq
            w_list.append(wi)
        W = torch.stack(w_list, dim=1) # (B, n)

        # Compute Z_S for ALL S in 0..N-1 ONCE!
        ZS_all = []
        for S in range(N):
            # group states by x & S
            zS = torch.zeros((B, N), dtype=torch.float64)
            groups = {}
            for x in range(N):
                k = x & S
                groups.setdefault(k, []).append(x)
            for k, idxs in groups.items():
                pk = p[:, idxs] # (B, m)
                denom = torch.clamp(pk.sum(dim=1, keepdim=True), min=1e-15) # (B, 1)
                pair = (pk.unsqueeze(2) * pk.unsqueeze(1)) / denom.unsqueeze(2) # (B, m, m)
                oi = torch.tensor([[idxs[a] | idxs[b] for b in range(len(idxs))] for a in range(len(idxs))], dtype=torch.long)
                zS.scatter_add_(1, oi.view(1, -1).expand(B, -1), pair.view(B, -1))
            ZS_all.append(zS)
        ZS_stack = torch.stack(ZS_all, dim=1) # (B, N, N)

        viol = torch.relu(H_Z0 - H)
        for t_val in t_list:
            th = 1.0 - torch.exp(-t_val * W) # (B, n)
            # weight of each S: (B, N)
            # S_bits: bits is (N, n)
            wS = (th.unsqueeze(1) * bits.unsqueeze(0) + (1.0 - th.unsqueeze(1)) * (1.0 - bits.unsqueeze(0))).prod(dim=2) # (B, N)
            Zt = (wS.unsqueeze(2) * ZS_stack).sum(dim=1) # (B, N)
            H_Zt = -(Zt * torch.log2(torch.clamp(Zt, min=1e-15))).sum(dim=1)
            viol = viol + torch.relu(H_Zt - H)

        # Also avoid trivial H=0
        loss = (maxp + 25.0 * viol + 5.0 * torch.relu(0.15 - H)).sum()
        loss.backward(); opt.step()

        if step % 100 == 99 or step == steps - 1:
            with torch.no_grad():
                ok = (viol < 1e-4) & (H > 0.15)
                if ok.any():
                    cand = torch.where(ok, maxp, torch.full_like(maxp, 9.0))
                    bi = int(torch.argmin(cand).item())
                    if cand[bi].item() < best_mp:
                        best_mp = cand[bi].item()
                        best_p = p[bi].numpy().copy()
    return best_mp, best_p

for n in [3, 4]:
    mp0, _ = search_min_maxp(n, [], steps=500, B=64)
    mp1, p1 = search_min_maxp(n, [0.7], steps=500, B=64)
    mp2, p2 = search_min_maxp(n, [0.3, 0.7, 1.5], steps=500, B=64)
    print(f"  n={n}: Jaw1 only -> min max_p = {mp0:.6f} | +Zt(0.7) -> {mp1:.6f} | +Zt(0.3,0.7,1.5) -> {mp2:.6f}", flush=True)
