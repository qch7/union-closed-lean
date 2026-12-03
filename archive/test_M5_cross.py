import math, random, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

YS = torch.sort(torch.cat([
    torch.linspace(0.0, 1.0, 17, dtype=torch.float64),
    torch.tensor([1e-5, 1e-4, 1e-3, 5e-3, 0.02, 0.05], dtype=torch.float64)
])).values

def compute_M_ind_pair(mu_A, mask_B, m):
    B = mu_A.shape[0]; G = YS.shape[0]
    ms = [None] * (m + 1); ms[m] = mu_A
    bs = [None] * (m + 1); bs[m] = mask_B
    for k in range(m - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
        bs[k] = bs[k + 1].view(B, 1 << k, 2).any(dim=2)
    V = torch.zeros((B, 1 << m), dtype=torch.float64)
    for k in range(m - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        u_prob = q.unsqueeze(2) + YS.view(1, 1, G) * (1.0 - q.unsqueeze(2))
        phi = (mk.unsqueeze(2) * h_t(u_prob)).sum(dim=1)
        V2 = V.view(B, K, 2); V0, V1 = V2[:, :, 0], V2[:, :, 1]
        b2 = bs[k + 1].view(B, K, 2); has0, has1 = b2[:, :, 0], b2[:, :, 1]
        cand = phi.unsqueeze(1) + (1.0 - YS).view(1, 1, G) * V0.unsqueeze(2) + YS.view(1, 1, G) * V1.unsqueeze(2)
        V_both = cand.max(dim=2).values
        V_only0 = phi[:, 0:1] + V0
        V_only1 = phi[:, -1:] + V1
        V = torch.where(has0 & has1, V_both, torch.where(has0, V_only0, torch.where(has1, V_only1, torch.zeros_like(V0))))
    return V[:, 0]

def compute_entropies(mu, n):
    B = mu.shape[0]
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    H_lvl = [None] * (n + 1)
    H_lvl[n] = torch.zeros((B, 1 << n), dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H2 = H_lvl[k + 1].view(B, K, 2)
        H_lvl[k] = h_t(q) + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
    return ms, H_lvl

def viol_M_cross(mu, n):
    B = mu.shape[0]
    ms, H_lvl = compute_entropies(mu, n)
    viols = [0.05 - H_lvl[0][:, 0]]
    for k in range(n):
        m = n - k; K = 1 << k; sub_sz = 1 << m
        mu_sub = mu.view(B, K, sub_sz); mk = ms[k]; active = mk > 1e-7
        mu_norm = mu_sub / torch.where(active, mk, torch.ones_like(mk)).unsqueeze(2)
        mask_sub = mu_sub > 1e-8
        M_self = compute_M_ind_pair(mu_norm.reshape(B * K, sub_sz), mask_sub.reshape(B * K, sub_sz), m).view(B, K)
        viols.append(torch.where(active, M_self - H_lvl[k], torch.full_like(M_self, -10.0)).max(dim=1).values)
        if m >= 2:
            half = 1 << (m - 1)
            mu_sub2 = mu_sub.view(B, K, 2, half)
            m0 = ms[k + 1].view(B, K, 2)[:, :, 0]; m1 = ms[k + 1].view(B, K, 2)[:, :, 1]
            both = (m0 > 1e-7) & (m1 > 1e-7)
            mu0 = mu_sub2[:, :, 0, :] / torch.where(m0 > 1e-7, m0, torch.ones_like(m0)).unsqueeze(2)
            mu1 = mu_sub2[:, :, 1, :] / torch.where(m1 > 1e-7, m1, torch.ones_like(m1)).unsqueeze(2)
            mask0 = mu_sub2[:, :, 0, :] > 1e-8; mask1 = mu_sub2[:, :, 1, :] > 1e-8
            M01 = compute_M_ind_pair(mu0.reshape(B * K, half), mask1.reshape(B * K, half), m - 1).view(B, K)
            M10 = compute_M_ind_pair(mu1.reshape(B * K, half), mask0.reshape(B * K, half), m - 1).view(B, K)
            H0 = H_lvl[k + 1].view(B, K, 2)[:, :, 0]; H1 = H_lvl[k + 1].view(B, K, 2)[:, :, 1]
            q = torch.where(both, m1 / (m0 + m1), torch.full_like(m0, 0.5))
            log_ratio = torch.log2(torch.clamp(q, 1e-9, 1.0 - 1e-9) / torch.clamp(1.0 - q, 1e-9, 1.0 - 1e-9))
            rhs = torch.minimum(H1, H0 + log_ratio)
            viols.append(torch.where(both, M01 - rhs, torch.full_like(M01, -10.0)).max(dim=1).values)
            viols.append(torch.where(both, M10 - rhs, torch.full_like(M10, -10.0)).max(dim=1).values)
    return torch.stack(viols, dim=1).max(dim=1).values, H_lvl[0][:, 0]

def close_uc(gens):
    s = set(gens)
    changed = True
    while changed:
        changed = False
        lst = list(s)
        for a in lst:
            for b in lst:
                u = a | b
                if u not in s: s.add(u); changed = True
    return sorted(s)

# Attack M_5^cross with B=160 (80 sharp 5-bit UC supports + 40 near-UC perturbations + 40 random sparse/full)
rng = random.Random(55)
n = 5; N = 32; B = 160
masks = torch.zeros((B, N), dtype=torch.float64)
# 80 sharp 5-bit UC supports (small max_p)
uc_pool = []
seen = set()
for _ in range(5000):
    k = rng.choice([3, 4, 5, 6])
    gens = rng.sample(range(N), k)
    if rng.random() < 0.7: gens[0] = 0
    f = tuple(close_uc(gens))
    if 3 <= len(f) <= 30 and f not in seen:
        seen.add(f)
        mp = max(sum(1 for e in f if (e >> (4-b)) & 1)/len(f) for b in range(5))
        uc_pool.append((mp, f))
uc_pool.sort()
for i in range(80):
    for e in uc_pool[i][1]: masks[i, e] = 1.0
for i in range(80, 120):
    # Perturb a sharp UC mask by dropping 1-2 elements
    f = list(uc_pool[i - 80][1])
    for e in f: masks[i, e] = 1.0
    if len(f) > 3:
        masks[i, rng.choice(f)] = 0.0
for i in range(120, 140):
    masks[i] = (torch.rand(N) < 0.45).to(torch.float64)
    if masks[i].sum() < 2: masks[i, 0] = 1.0; masks[i, 31] = 1.0
masks[140:] = 1.0

torch.manual_seed(55)
idx = torch.arange(N)
bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
logits = (torch.randn((B, N), dtype=torch.float64) * 0.5).requires_grad_(True)
opt = torch.optim.Adam([logits], lr=0.05)
best = 9.0; wit = None
for step in range(450):
    opt.zero_grad()
    ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
    mu = ex / ex.sum(dim=1, keepdim=True)
    viol, H_val = viol_M_cross(mu, n)
    p = mu @ bmat
    obj = p.max(dim=1).values
    pen = 20.0 if step < 150 else (100.0 if step < 300 else 400.0)
    loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
    loss.backward(); opt.step()
    if step % 30 == 0 or step == 449:
        with torch.no_grad():
            f = viol <= 1e-5
            if f.any():
                fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                bi = int(torch.argmin(fo).item())
                if fo[bi].item() < best:
                    best = fo[bi].item()
                    wit = (p[bi].numpy().copy(), H_val[bi].item(), viol[bi].item(), mu[bi].numpy().copy(), bi)
        if step % 90 == 0 or step == 449:
            print(f"step {step:3d}: best feasible max_p = {best:.6f} (n_feas={int(f.sum().item())})", flush=True)

print(f"\n[NUCLEAR M_5^cross] FINAL MIN max_p = {best:.6f}")
if wit is not None:
    p0, h0, v0, mu0, bi = wit
    supp = [(bin(u)[2:].zfill(n), round(mu0[u], 4)) for u in range(N) if mu0[u] > 1e-3]
    print(f"  bi={bi} | p={np.round(p0,5)} | H={h0:.5f} | viol={v0:.2e} | |supp|={len(supp)} | supp[:8]={supp[:8]}")
