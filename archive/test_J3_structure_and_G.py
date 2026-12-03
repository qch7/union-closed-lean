import math, numpy as np, torch

torch.set_num_threads(4)

def eval_J_and_G(mu, n):
    B = mu.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
    G = torch.zeros((B, N), dtype=torch.float64)
    ms = [None] * (n + 1); ms[n] = mu
    for k in range(n - 1, -1, -1):
        ms[k] = ms[k + 1].view(B, 1 << k, 2).sum(dim=2)
    max_v = torch.full((B,), -1e9, dtype=torch.float64)
    for k in range(n - 1, -1, -1):
        K = 1 << k
        m2 = ms[k + 1].view(B, K, 2)
        m0 = m2[:, :, 0]; m1 = m2[:, :, 1]; mk = ms[k]
        active = (m0 > 1e-9) & (m1 > 1e-9)
        idx0 = torch.arange(0, 2 * K, 2); idx1 = torch.arange(1, 2 * K, 2)
        C01 = C[:, idx0, idx1]; H0 = H[:, idx0]; H1 = H[:, idx1]
        lr = torch.log2(torch.clamp(m1, min=1e-30) / torch.clamp(m0, min=1e-30))
        vA = torch.where(active, C01 - H1, torch.full_like(C01, -1e9))
        vB = torch.where(active, C01 - H0 - lr, torch.full_like(C01, -1e9))
        max_v = torch.maximum(max_v, torch.maximum(vA, vB).max(dim=1).values)
        q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
        qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
        hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q),
                         -qc * torch.log2(qc) - (1.0 - qc) * torch.log2(1.0 - qc))
        H2 = H.view(B, K, 2)
        H = hq + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
        G2 = G.view(B, K, 2)
        g_loc = torch.where(q > 0.5, 1.0 - hq, torch.zeros_like(q))
        G = g_loc + (1.0 - q) * G2[:, :, 0] + q * G2[:, :, 1]
        if k > 0:
            x = q[:, :, None].expand(B, K, K); y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y); mn = torch.minimum(x, y)
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                             -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
            C4 = C.view(B, K, 2, K, 2)
            C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_v, H[:, 0], G[:, 0]

# TEST 1: For J_3 with p1 < 0.5 and p2 < 0.5 (and p2 > 0.01), what is MIN (p2 + p3) and MIN p3?
n = 3; N = 8
idx = torch.arange(N)
bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)

masks_list = []
for mask in range(1, 256):
    elems = [u for u in range(8) if (mask >> u) & 1]
    if len(elems) < 2: continue
    b0 = [(u >> 2) & 1 for u in elems]
    b1 = [(u >> 1) & 1 for u in elems]
    b2 = [u & 1 for u in elems]
    if sum(b0) == 0 or sum(b0) == len(elems): continue
    if sum(b1) == 0 or sum(b2) == 0: continue
    masks_list.append([(mask >> u) & 1 for u in range(8)])

masks_t = torch.tensor(masks_list, dtype=torch.float64).repeat(4, 1)
BR = masks_t.shape[0]

def run_opt(mode_name, obj_fn, extra_viol_fn, seed=101, steps=700):
    torch.manual_seed(seed)
    logits = (torch.randn((BR, 8), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.04)
    best = 99.0; wit = None
    for step in range(steps):
        opt.zero_grad()
        ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks_t
        mu = ex / ex.sum(dim=1, keepdim=True)
        vJ, H, G = eval_J_and_G(mu, 3)
        p = mu @ bmat
        viol = torch.maximum(vJ, extra_viol_fn(p, H, G))
        obj = obj_fn(p, H, G)
        pen = 15.0 if step < 250 else (80.0 if step < 500 else 300.0)
        loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
        loss.backward(); opt.step()
        if step % 25 == 0 or step == steps - 1:
            with torch.no_grad():
                f = viol <= 1e-5
                if f.any():
                    fo = torch.where(f, obj, torch.full_like(obj, 99.0))
                    bi = int(torch.argmin(fo).item())
                    if fo[bi].item() < best:
                        best = fo[bi].item()
                        wit = (p[bi].numpy().copy(), H[bi].item(), G[bi].item(), mu[bi].numpy().copy())
    print(f"[{mode_name}] MIN = {best:.6f}")
    if wit is not None:
        p0, H0, G0, m0 = wit
        supp = [(bin(u)[2:].zfill(3), round(m0[u], 5)) for u in range(8) if m0[u] > 1e-4]
        print(f"   p={np.round(p0,5)} H={H0:.5f} G={G0:.5f} supp={supp}")

# 1a: p1 < 0.5, p2 < 0.5, p2 >= 0.01 -> min (p2 + p3)
run_opt("p1<=0.499, 0.01<=p2<=0.499: min(p2+p3)",
        lambda p, H, G: p[:, 1] + p[:, 2],
        lambda p, H, G: torch.maximum(p[:, 0] - 0.499, torch.maximum(p[:, 1] - 0.499, 0.01 - p[:, 1])),
        seed=101)

# 1b: p1 < 0.5, p3 < 0.5, p3 >= 0.01 -> min (p2 + p3)
run_opt("p1<=0.499, 0.01<=p3<=0.499: min(p2+p3)",
        lambda p, H, G: p[:, 1] + p[:, 2],
        lambda p, H, G: torch.maximum(p[:, 0] - 0.499, torch.maximum(p[:, 2] - 0.499, 0.01 - p[:, 2])),
        seed=102)

# 1c: ALL J_3 with G >= 0.05 -> min (Delta / G) where Delta = sum(p) - 0.5*H
run_opt("J_3, G>=0.05: min (Delta / G)",
        lambda p, H, G: (p.sum(dim=1) - 0.5 * H) / torch.clamp(G, min=0.05),
        lambda p, H, G: 0.05 - G,
        seed=103)

# 1d: J_4 random starts (1024 starts), G >= 0.05 -> min (Delta / G)
n4 = 4; N4 = 16
idx4 = torch.arange(N4)
bmat4 = torch.stack([((idx4 >> (n4 - 1 - k)) & 1).to(torch.float64) for k in range(n4)], dim=1)
torch.manual_seed(104)
B4 = 1024
# random sparse masks + dense
rmask = (torch.rand((B4, N4)) < 0.55).to(torch.float64)
rmask[:256] = 1.0
# ensure at least 3 ones
for i in range(B4):
    if rmask[i].sum() < 3:
        rmask[i, :4] = 1.0
logits4 = (torch.randn((B4, N4), dtype=torch.float64) * 1.5).requires_grad_(True)
opt4 = torch.optim.Adam([logits4], lr=0.04)
best4 = 99.0; wit4 = None
for step in range(800):
    opt4.zero_grad()
    ex = torch.exp(logits4 - logits4.max(dim=1, keepdim=True).values) * rmask
    mu = ex / ex.sum(dim=1, keepdim=True)
    vJ, H, G = eval_J_and_G(mu, 4)
    p = mu @ bmat4
    viol = torch.maximum(vJ, 0.05 - G)
    obj = (p.sum(dim=1) - 0.5 * H) / torch.clamp(G, min=0.05)
    pen = 15.0 if step < 300 else (80.0 if step < 600 else 300.0)
    loss = (obj + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
    loss.backward(); opt4.step()
    if step % 25 == 0 or step == 799:
        with torch.no_grad():
            f = viol <= 1e-5
            if f.any():
                fo = torch.where(f, obj, torch.full_like(obj, 99.0))
                bi = int(torch.argmin(fo).item())
                if fo[bi].item() < best4:
                    best4 = fo[bi].item()
                    wit4 = (p[bi].numpy().copy(), H[bi].item(), G[bi].item())
print(f"[J_4, G>=0.05: min (Delta / G)] MIN = {best4:.6f}")
if wit4 is not None:
    print(f"   p={np.round(wit4[0],5)} H={wit4[1]:.5f} G={wit4[2]:.5f}")
