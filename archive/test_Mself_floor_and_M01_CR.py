import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def compute_M_ind_pair(muA, suppB, m, G=35):
    N = muA.shape[0]
    YS = torch.linspace(0.0, 1.0, G, dtype=torch.float64)
    V = torch.zeros((N, 1 << m), dtype=torch.float64)
    has = suppB.clone()
    ms = [None] * (m + 1); ms[m] = muA
    for k in range(m - 1, -1, -1):
        ms[k] = ms[k + 1].view(N, 1 << k, 2).sum(dim=2)
    for k in range(m - 1, -1, -1):
        K = 1 << k; m2 = ms[k + 1].view(N, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:, :, 1] / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        q3 = q.unsqueeze(2); ys3 = YS.view(1, 1, G)
        r = q3 + ys3 - q3 * ys3
        phi = (mk.unsqueeze(2) * h_t(r)).sum(dim=1)
        V2 = V.view(N, K, 2); b2 = has.view(N, K, 2)
        has = b2[:, :, 0] | b2[:, :, 1]
        cand = phi.unsqueeze(1) + (1.0 - YS).view(1, 1, G) * V2[:, :, 0:1] + YS.view(1, 1, G) * V2[:, :, 1:2]
        V = torch.where(
            b2[:, :, 0] & b2[:, :, 1], cand.max(dim=2).values,
            torch.where(b2[:, :, 0], phi[:, 0:1] + V2[:, :, 0],
                        torch.where(b2[:, :, 1], phi[:, -1:] + V2[:, :, 1], torch.zeros_like(V2[:, :, 0])))
        )
    return V[:, 0]

def compute_chain_H(mu, n):
    B = mu.shape[0]
    ms = [None]*(n+1); ms[n] = mu
    for k in range(n-1, -1, -1):
        ms[k] = ms[k+1].view(B, 1<<k, 2).sum(dim=2)
    H_step = []
    for k in range(n):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H_step.append((mk * h_t(q)).sum(dim=1))
    H_step = torch.stack(H_step, dim=1)
    H_lvl = [None]*(n+1); H_lvl[n] = torch.zeros((B, 1<<n), dtype=torch.float64)
    for k in range(n-1, -1, -1):
        K = 1<<k; m2 = ms[k+1].view(B, K, 2); mk = ms[k]
        q = torch.where(mk > 1e-15, m2[:,:,1]/torch.where(mk>1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        H2 = H_lvl[k+1].view(B, K, 2)
        H_lvl[k] = h_t(q) + (1-q)*H2[:,:,0] + q*H2[:,:,1]
    return ms, H_lvl, H_step

def opt_class(n, mode="Mself", B=192, steps=350, seed=42):
    torch.manual_seed(seed)
    N = 1 << n; idx = torch.arange(N)
    bmat = torch.stack([((idx >> (n-1-k)) & 1).to(torch.float64) for k in range(n)], dim=1)
    masks = (torch.rand((B, N)) < 0.55).to(torch.float64)
    masks[:B//4] = 1.0
    for i in range(B):
        if masks[i].sum() < 2: masks[i, 0] = 1.0; masks[i, N-1] = 1.0
    logits = (torch.randn((B, N), dtype=torch.float64)*1.3).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.05)
    best = 9.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks
        mu = ex / ex.sum(dim=1, keepdim=True)
        ms, H_lvl, H_step = compute_chain_H(mu, n)
        viols = [0.15 - H_lvl[0][:, 0]]
        for k in range(n):
            m = n - k; K = 1 << k; sub_sz = 1 << m
            mu_sub = mu.view(B, K, sub_sz); mk = ms[k]; active = mk > 1e-7
            if mode in ("Mself", "Mcross"):
                mu_norm = mu_sub / torch.where(active, mk, torch.ones_like(mk)).unsqueeze(2)
                M_self = compute_M_ind_pair(mu_norm.reshape(B*K, sub_sz), (mu_sub > 1e-8).reshape(B*K, sub_sz), m).view(B, K)
                viols.append(torch.where(active, M_self - H_lvl[k], torch.full_like(M_self, -10.0)).max(dim=1).values)
            if mode in ("M01", "Mcross") and m >= 2:
                half = 1 << (m - 1); mu_sub2 = mu_sub.view(B, K, 2, half)
                m0 = ms[k+1].view(B, K, 2)[:,:,0]; m1 = ms[k+1].view(B, K, 2)[:,:,1]
                both = (m0 > 1e-7) & (m1 > 1e-7)
                mu0 = mu_sub2[:,:,0,:] / torch.where(m0>1e-7, m0, torch.ones_like(m0)).unsqueeze(2)
                M01 = compute_M_ind_pair(mu0.reshape(B*K, half), (mu_sub2[:,:,1,:]>1e-8).reshape(B*K, half), m-1).view(B, K)
                H0 = H_lvl[k+1].view(B, K, 2)[:,:,0]; H1 = H_lvl[k+1].view(B, K, 2)[:,:,1]
                q = torch.where(both, m1/(m0+m1), torch.full_like(m0, 0.5))
                rhs = torch.minimum(H1, H0 + torch.log2(torch.clamp(q,1e-9,1-1e-9)/torch.clamp(1-q,1e-9,1-1e-9)))
                viols.append(torch.where(both, M01 - rhs, torch.full_like(M01, -10.0)).max(dim=1).values)
                if mode == "Mcross":
                    mu1 = mu_sub2[:,:,1,:] / torch.where(m1>1e-7, m1, torch.ones_like(m1)).unsqueeze(2)
                    M10 = compute_M_ind_pair(mu1.reshape(B*K, half), (mu_sub2[:,:,0,:]>1e-8).reshape(B*K, half), m-1).view(B, K)
                    viols.append(torch.where(both, M10 - rhs, torch.full_like(M10, -10.0)).max(dim=1).values)
        viol = torch.stack(viols, dim=1).max(dim=1).values
        p = mu @ bmat
        max_p = p.max(dim=1).values
        pen = 20.0 if step < 120 else (100.0 if step < 240 else 400.0)
        loss = (max_p + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, max_p, torch.full_like(max_p, 9.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (p[bi].numpy().copy(), H_lvl[0][bi, 0].item(), (mu[bi] > 1e-5).sum().item())
    print(f"  [n={n} {mode:6s}] MIN max_p = {best:.6f} | wit={('p='+str(np.round(wit[0],4))+' H='+str(round(wit[1],3))+' |S|='+str(wit[2])) if wit else None}", flush=True)

print("=== 1. SUBTREE (M-self) FLOOR FOR n=3, 4, 5 ===")
opt_class(3, "Mself", B=192, steps=350, seed=1)
opt_class(4, "Mself", B=192, steps=350, seed=2)
opt_class(5, "Mself", B=128, steps=300, seed=3)

print("\n=== 2. ULTRA-MINIMAL M_5^01 FLOOR ===")
opt_class(5, "M01", B=128, steps=300, seed=4)
