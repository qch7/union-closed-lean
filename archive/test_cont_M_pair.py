import math, random, numpy as np, torch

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

# 1. Test our hand-constructed continuous X = {000:0.3, 001:0.25, 101:0.25, 011:0.1, 111:0.1} and Y = {010:0.5, 110:0.5}
X_hand = torch.tensor([[0.30, 0.25, 0.0, 0.10, 0.0, 0.25, 0.0, 0.10]], dtype=torch.float64)
Y_hand = torch.tensor([[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0]], dtype=torch.float64)
vX, HX = viol_M_cross(X_hand, 3)
vY, HY = viol_M_cross(Y_hand, 3)
MXY = compute_M_ind_pair(X_hand, Y_hand > 1e-8, 3)
MYX = compute_M_ind_pair(Y_hand, X_hand > 1e-8, 3)
print(f"[HAND TEST] vX={vX.item():.4f}, vY={vY.item():.4f}, HX={HX.item():.4f}, HY={HY.item():.4f}, MXY={MXY.item():.4f}, MYX={MYX.item():.4f}", flush=True)

# 2. Continuous PyTorch attack on: X, Y in M_3^cross + ONLY M(X, Y) <= HX (any t in [0,1])
#    AND BOTH M(X, Y), M(Y, X) <= min(HX, HY) (any t in [0,1])!
def attack_cont_pair(d, mode="only_MXY_HX", B=256, steps=600, seed=300):
    torch.manual_seed(seed)
    N = 1 << d
    idx = torch.arange(N)
    bmat = torch.stack([((idx >> (d - 1 - k)) & 1).to(torch.float64) for k in range(d)], dim=1)
    # Seed with diverse sparse masks including our hand test!
    masksX = (torch.rand((B, N)) < 0.55).to(torch.float64)
    masksY = (torch.rand((B, N)) < 0.45).to(torch.float64)
    if d == 3:
        masksX[0] = torch.tensor([1,1,0,1,0,1,0,1], dtype=torch.float64)
        masksY[0] = torch.tensor([0,0,1,0,0,0,1,0], dtype=torch.float64)
        masksX[1:30] = torch.tensor([1,1,0,1,0,1,0,1], dtype=torch.float64)
        masksY[1:30] = torch.tensor([0,0,1,0,0,0,1,0], dtype=torch.float64)
    for i in range(B):
        if masksX[i].sum() < 2: masksX[i, 0] = 1.0; masksX[i, N-1] = 1.0
        if masksY[i].sum() < 2: masksY[i, 2 % N] = 1.0; masksY[i, N-1] = 1.0
    logX = (torch.randn((B, N), dtype=torch.float64) * 1.2).requires_grad_(True)
    logY = (torch.randn((B, N), dtype=torch.float64) * 1.2).requires_grad_(True)
    log_t = (torch.randn((B,), dtype=torch.float64) * 0.5).requires_grad_(True)
    opt = torch.optim.Adam([logX, logY, log_t], lr=0.05)
    best = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        exX = torch.exp(logX - logX.max(dim=1, keepdim=True).values) * masksX
        X = exX / exX.sum(dim=1, keepdim=True)
        exY = torch.exp(logY - logY.max(dim=1, keepdim=True).values) * masksY
        Y = exY / exY.sum(dim=1, keepdim=True)
        t = torch.sigmoid(log_t)
        vX, HX = viol_M_cross(X, d)
        vY, HY = viol_M_cross(Y, d)
        MXY = compute_M_ind_pair(X, Y > 1e-8, d)
        MYX = compute_M_ind_pair(Y, X > 1e-8, d)
        Hmin = torch.minimum(HX, HY)
        if mode == "only_MXY_HX":
            viol = torch.stack([vX, vY, MXY - HX], dim=1).max(dim=1).values
        elif mode == "both_min":
            viol = torch.stack([vX, vY, MXY - Hmin, MYX - Hmin], dim=1).max(dim=1).values
        pX = X @ bmat; pY = Y @ bmat
        obj = ((1.0 - t).unsqueeze(1) * pX + t.unsqueeze(1) * pY).max(dim=1).values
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
                        wit = (t[bi].item(), pX[bi].numpy().copy(), pY[bi].numpy().copy(),
                               HX[bi].item(), HY[bi].item(), MXY[bi].item(), MYX[bi].item(),
                               X[bi].numpy().copy(), Y[bi].numpy().copy())
    print(f"[CONT d={d}, {mode:12s}] MIN max_p (ANY t) = {best:.6f}", flush=True)
    if wit is not None:
        t0, px0, py0, hx0, hy0, mxy0, myx0, x0, y0 = wit
        print(f"   t={t0:.4f}, PX={np.round(px0,4)}, PY={np.round(py0,4)}, HX={hx0:.4f}, HY={hy0:.4f}, MXY={mxy0:.4f}, MYX={myx0:.4f}", flush=True)
        if best < 0.495:
            sx = [(bin(u)[2:].zfill(d), round(x0[u],3)) for u in range(N) if x0[u]>1e-3]
            sy = [(bin(u)[2:].zfill(d), round(y0[u],3)) for u in range(N) if y0[u]>1e-3]
            print(f"   X={sx}\n   Y={sy}", flush=True)

attack_cont_pair(3, "only_MXY_HX", B=256, steps=600, seed=301)
attack_cont_pair(3, "both_min", B=256, steps=600, seed=302)
