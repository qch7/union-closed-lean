import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return torch.where((x < 1e-12) | (x > 1.0 - 1e-12), torch.zeros_like(x),
                       -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))

YS = torch.sort(torch.cat([
    torch.linspace(0.0, 1.0, 25, dtype=torch.float64),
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
        m2 = ms[k + 1].view(B, K, 2)
        mk = ms[k]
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
        m2 = ms[k + 1].view(B, K, 2)
        mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H2 = H_lvl[k + 1].view(B, K, 2)
        H_lvl[k] = h_t(q) + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
    return ms, H_lvl

def viol_M_cross(mu, n, include_B=True, include_self=True):
    B = mu.shape[0]
    ms, H_lvl = compute_entropies(mu, n)
    viols = [0.05 - H_lvl[0][:, 0]]
    for k in range(n):
        m = n - k; K = 1 << k; sub_sz = 1 << m
        mu_sub = mu.view(B, K, sub_sz)
        mk = ms[k]; active = mk > 1e-7
        mu_norm = mu_sub / torch.where(active, mk, torch.ones_like(mk)).unsqueeze(2)
        mask_sub = mu_sub > 1e-8
        if include_self or m == 1:
            M_self = compute_M_ind_pair(mu_norm.reshape(B * K, sub_sz), mask_sub.reshape(B * K, sub_sz), m).view(B, K)
            v_self = torch.where(active, M_self - H_lvl[k], torch.full_like(M_self, -10.0))
            viols.append(v_self.max(dim=1).values)
        if m >= 2:
            half = 1 << (m - 1)
            mu_sub2 = mu_sub.view(B, K, 2, half)
            m0 = ms[k + 1].view(B, K, 2)[:, :, 0]
            m1 = ms[k + 1].view(B, K, 2)[:, :, 1]
            both = (m0 > 1e-7) & (m1 > 1e-7)
            mu0 = mu_sub2[:, :, 0, :] / torch.where(m0 > 1e-7, m0, torch.ones_like(m0)).unsqueeze(2)
            mu1 = mu_sub2[:, :, 1, :] / torch.where(m1 > 1e-7, m1, torch.ones_like(m1)).unsqueeze(2)
            mask0 = mu_sub2[:, :, 0, :] > 1e-8
            mask1 = mu_sub2[:, :, 1, :] > 1e-8
            M01 = compute_M_ind_pair(mu0.reshape(B * K, half), mask1.reshape(B * K, half), m - 1).view(B, K)
            M10 = compute_M_ind_pair(mu1.reshape(B * K, half), mask0.reshape(B * K, half), m - 1).view(B, K)
            H0 = H_lvl[k + 1].view(B, K, 2)[:, :, 0]
            H1 = H_lvl[k + 1].view(B, K, 2)[:, :, 1]
            if include_B:
                q = torch.where(both, m1 / (m0 + m1), torch.full_like(m0, 0.5))
                log_ratio = torch.log2(torch.clamp(q, 1e-9, 1.0 - 1e-9) / torch.clamp(1.0 - q, 1e-9, 1.0 - 1e-9))
                rhs = torch.minimum(H1, H0 + log_ratio)
            else:
                rhs = H1
            v01 = torch.where(both, M01 - rhs, torch.full_like(M01, -10.0))
            v10 = torch.where(both, M10 - rhs, torch.full_like(M10, -10.0))
            viols.append(v01.max(dim=1).values)
            viols.append(v10.max(dim=1).values)
    return torch.stack(viols, dim=1).max(dim=1).values, H_lvl[0][:, 0]

def enum_uc_masks(n):
    N = 1 << n
    out = []
    for mask in range(1, 1 << N):
        elems = [x for x in range(N) if (mask >> x) & 1]
        if len(elems) < 2: continue
        ok = True
        for a in elems:
            for b in elems:
                if not ((mask >> (a | b)) & 1):
                    ok = False; break
            if not ok: break
        if ok:
            v = [1.0 if ((mask >> x) & 1) else 0.0 for x in range(N)]
            out.append(v)
    return out

# 1. Exhaustive UC-seeded + random sparse attack at n=3 (M_cross, M_cross_no_B, M_cross_no_self)
def attack_n(n, include_B=True, include_self=True, B=320, steps=600, seed=100):
    torch.manual_seed(seed)
    N = 1 << n
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    masks = (torch.rand((B, N)) < 0.5).to(torch.float64)
    if n == 3:
        uc = enum_uc_masks(3)
        for i in range(min(len(uc), B // 2)):
            masks[i] = torch.tensor(uc[i], dtype=torch.float64)
        # Also include non-UC masks with 000 missing and present
        masks[len(uc):len(uc)+30] = (torch.rand((30, N)) < 0.7).to(torch.float64)
    else:
        masks[:B//4] = 1.0
        masks[B//4:B//2] = (torch.rand((B//4, N)) < 0.35).to(torch.float64)
    for i in range(B):
        if masks[i].sum() < 2: masks[i, 0] = 1.0; masks[i, N - 1] = 1.0
    logits = (torch.randn((B, N), dtype=torch.float64) * 1.2).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)
    best = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
        mu = ex / ex.sum(dim=1, keepdim=True)
        viol, H_val = viol_M_cross(mu, n, include_B=include_B, include_self=include_self)
        p = mu @ bmat
        obj = p.max(dim=1).values
        pen = 20.0 if step < 200 else (100.0 if step < 400 else 400.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (p[bi].numpy().copy(), H_val[bi].item(), viol[bi].item(), mu[bi].numpy().copy())
    tag = f"n={n}, B={include_B}, self={include_self}"
    print(f"[{tag:24s}] MIN max_p = {best:.6f}", flush=True)
    if wit is not None:
        p0, h0, v0, mu0 = wit
        supp = [(bin(u)[2:].zfill(n), round(mu0[u], 4)) for u in range(N) if mu0[u] > 1e-3]
        print(f"   p={np.round(p0,5)} | H={h0:.5f} | viol={v0:.2e} | supp={supp[:8]}", flush=True)

attack_n(3, include_B=True, include_self=True, B=320, steps=600, seed=101)
attack_n(3, include_B=False, include_self=True, B=320, steps=600, seed=102)
attack_n(3, include_B=True, include_self=False, B=320, steps=600, seed=103)

# 2. Continuous 2-leaf tensor-power attack on M_2^cross and M_3^cross!
def attack_cont_2leaf(d, B=256, steps=600, seed=200):
    torch.manual_seed(seed)
    N = 1 << d
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (d - 1 - k)) & 1).to(torch.float64) for k in range(d)], dim=1)
    masksX = (torch.rand((B, N)) < 0.6).to(torch.float64)
    masksY = (torch.rand((B, N)) < 0.6).to(torch.float64)
    if d == 3:
        uc = enum_uc_masks(3)
        for i in range(B // 2):
            masksX[i] = torch.tensor(uc[np.random.randint(len(uc))], dtype=torch.float64)
            masksY[i] = torch.tensor(uc[np.random.randint(len(uc))], dtype=torch.float64)
    for i in range(B):
        if masksX[i].sum() < 2: masksX[i, 0] = 1.0; masksX[i, N-1] = 1.0
        if masksY[i].sum() < 2: masksY[i, 0] = 1.0; masksY[i, N-1] = 1.0
    logX = (torch.randn((B, N), dtype=torch.float64) * 1.2).requires_grad_(True)
    logY = (torch.randn((B, N), dtype=torch.float64) * 1.2).requires_grad_(True)
    log_p1 = (torch.randn((B,), dtype=torch.float64) * 0.5).requires_grad_(True)
    opt = torch.optim.Adam([logX, logY, log_p1], lr=0.05)
    best = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        exX = torch.exp(logX - logX.max(dim=1, keepdim=True).values) * masksX
        X = exX / exX.sum(dim=1, keepdim=True)
        exY = torch.exp(logY - logY.max(dim=1, keepdim=True).values) * masksY
        Y = exY / exY.sum(dim=1, keepdim=True)
        p1 = 0.01 + 0.49 * torch.sigmoid(log_p1)
        vX, HX = viol_M_cross(X, d, True, True)
        vY, HY = viol_M_cross(Y, d, True, True)
        mX = X > 1e-8; mY = Y > 1e-8
        MXY = compute_M_ind_pair(X, mY, d)
        MYX = compute_M_ind_pair(Y, mX, d)
        Hmin = torch.minimum(HX, HY)
        # Also root M_self((1-p1)X + p1 Y, supp(X) and supp(Y)) <= (1-p1)HX + p1 HY
        # Exact phi for mixture is (1-p1)*phi_X + p1*phi_Y; wait: upper-bounded? No, compute exact via 1 extra bit?
        # Even simpler: check MXY <= Hmin and MYX <= Hmin first! (If even that holds >= 0.5, stronger holds too!)
        viol = torch.stack([vX, vY, MXY - Hmin, MYX - Hmin], dim=1).max(dim=1).values
        pX = X @ bmat; pY = Y @ bmat
        p_leaf = (1.0 - p1).unsqueeze(1) * pX + p1.unsqueeze(1) * pY
        obj = torch.maximum(p1, p_leaf.max(dim=1).values)
        pen = 20.0 if step < 200 else (100.0 if step < 400 else 400.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 30 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (p1[bi].item(), pX[bi].numpy().copy(), pY[bi].numpy().copy(), HX[bi].item(), HY[bi].item(), viol[bi].item())
    print(f"[CONT 2-leaf tensor d={d}] MIN max_p = {best:.6f}", flush=True)
    if wit is not None:
        print(f"   p1={wit[0]:.4f}, pX={np.round(wit[1],4)}, pY={np.round(wit[2],4)}, HX={wit[3]:.4f}, HY={wit[4]:.4f}, viol={wit[5]:.2e}", flush=True)

attack_cont_2leaf(2, B=256, steps=600, seed=201)
attack_cont_2leaf(3, B=256, steps=600, seed=202)
