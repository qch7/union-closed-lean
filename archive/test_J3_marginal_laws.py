import math, numpy as np, torch

torch.set_num_threads(4)

def eval_J(mu, n):
    B = mu.shape[0]; N = 1 << n
    C = torch.zeros((B, N, N), dtype=torch.float64)
    H = torch.zeros((B, N), dtype=torch.float64)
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
        if k > 0:
            q = torch.where(mk > 1e-15, m1 / torch.where(mk > 1e-15, mk, torch.ones_like(mk)), torch.zeros_like(mk))
            qc = torch.clamp(q, 1e-12, 1.0 - 1e-12)
            hq = torch.where((q < 1e-12) | (q > 1.0 - 1e-12), torch.zeros_like(q),
                             -qc * torch.log2(qc) - (1.0 - qc) * torch.log2(1.0 - qc))
            H2 = H.view(B, K, 2)
            H = hq + (1.0 - q) * H2[:, :, 0] + q * H2[:, :, 1]
            x = q[:, :, None].expand(B, K, K); y = q[:, None, :].expand(B, K, K)
            mx = torch.maximum(x, y); mn = torch.minimum(x, y)
            xc = torch.clamp(mx, 1e-12, 1.0 - 1e-12)
            hb = torch.where((mx < 1e-12) | (mx > 1.0 - 1e-12), torch.zeros_like(mx),
                             -xc * torch.log2(xc) - (1.0 - xc) * torch.log2(1.0 - xc))
            C4 = C.view(B, K, 2, K, 2)
            C = hb + (1-mx)*C4[:,:,0,:,0] + torch.clamp(y-x,min=0.0)*C4[:,:,0,:,1] + torch.clamp(x-y,min=0.0)*C4[:,:,1,:,0] + mn*C4[:,:,1,:,1]
    return max_v

# TEST 1: For ALL nu in J_3 with 0 < p1 < 0.5 and p2 > 0, p3 > 0, what is MIN (p2 + p3)?!
# Check ALL 247 masks of n = 3 (with p1 > 0, p2 > 0, p3 > 0) simultaneously!!
n = 3; N = 8
idx = torch.arange(N)
bmat = torch.stack([((idx >> (n - 1 - k)) & 1).to(torch.float64) for k in range(n)], dim=1)

masks_list = []
for mask in range(1, 256):
    elems = [u for u in range(8) if (mask >> u) & 1]
    if len(elems) < 2: continue
    # require all 3 coordinates non-identically-zero and bit 1 non-constant
    b0 = [(u >> 2) & 1 for u in elems]
    b1 = [(u >> 1) & 1 for u in elems]
    b2 = [u & 1 for u in elems]
    if sum(b0) == 0 or sum(b0) == len(elems): continue
    if sum(b1) == 0 or sum(b2) == 0: continue
    masks_list.append([(mask >> u) & 1 for u in range(8)])

masks_t = torch.tensor(masks_list, dtype=torch.float64)
B = len(masks_list)
# Run 4 restarts per mask!
masks_rep = masks_t.repeat(4, 1)
BR = masks_rep.shape[0]
torch.manual_seed(42)
logits = (torch.randn((BR, 8), dtype=torch.float64) * 1.5).requires_grad_(True)
opt = torch.optim.Adam([logits], lr=0.04)

best_s23 = 9.0; w_s23 = None
for step in range(800):
    opt.zero_grad()
    ex = torch.exp(logits - logits.max(dim=1, keepdim=True).values) * masks_rep
    mu = ex / ex.sum(dim=1, keepdim=True)
    vJ = eval_J(mu, 3)
    p = mu @ bmat
    # constrain p1 <= 0.499 AND p2 >= 1e-3, p3 >= 1e-3
    v_p = torch.maximum(p[:, 0] - 0.499, torch.maximum(1e-3 - p[:, 1], 1e-3 - p[:, 2]))
    viol = torch.maximum(vJ, v_p)
    s23 = p[:, 1] + p[:, 2]
    pen = 15.0 if step < 300 else (80.0 if step < 600 else 300.0)
    loss = (s23 + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
    loss.backward(); opt.step()
    if step % 25 == 0 or step == 799:
        with torch.no_grad():
            f = viol <= 1e-5
            if f.any():
                fs = torch.where(f, s23, torch.full_like(s23, 9.0))
                bi = int(torch.argmin(fs).item())
                if fs[bi].item() < best_s23:
                    best_s23 = fs[bi].item()
                    w_s23 = (p[bi].numpy().copy(), mu[bi].numpy().copy())

print(f"EXHAUSTIVE ALL {B} masks of n=3 (x4 restarts) with 0 < p1 < 0.5, p2,p3 > 0:")
print(f"  MIN (p2 + p3) = {best_s23:.6f}")
print(f"  p = {np.round(w_s23[0], 5)}")
print(f"  mu = {[(bin(u)[2:].zfill(3), round(w_s23[1][u], 5)) for u in range(8) if w_s23[1][u] > 1e-4]}")

# TEST 2: ALSO check MIN (p2 + p3) WITHOUT requiring p1 < 0.5, instead check MIN (p1 + p2 + p3) and MIN max(p1+p2, p1+p3, p2+p3) when p1,p2,p3 >= 1e-2!
torch.manual_seed(43)
logits2 = (torch.randn((BR, 8), dtype=torch.float64) * 1.5).requires_grad_(True)
opt2 = torch.optim.Adam([logits2], lr=0.04)
best_maxpair = 9.0; w_mp = None
for step in range(700):
    opt2.zero_grad()
    ex = torch.exp(logits2 - logits2.max(dim=1, keepdim=True).values) * masks_rep
    mu = ex / ex.sum(dim=1, keepdim=True)
    vJ = eval_J(mu, 3)
    p = mu @ bmat
    v_p = torch.maximum(1e-2 - p[:, 0], torch.maximum(1e-2 - p[:, 1], 1e-2 - p[:, 2]))
    viol = torch.maximum(vJ, v_p)
    mpair = torch.maximum(p[:, 0] + p[:, 1], torch.maximum(p[:, 0] + p[:, 2], p[:, 1] + p[:, 2]))
    pen = 15.0 if step < 250 else 200.0
    loss = (mpair + pen * torch.clamp(viol + 1e-6, min=0.0)).sum()
    loss.backward(); opt2.step()
    if step % 25 == 0 or step == 699:
        with torch.no_grad():
            f = viol <= 1e-5
            if f.any():
                fs = torch.where(f, mpair, torch.full_like(mpair, 9.0))
                bi = int(torch.argmin(fs).item())
                if fs[bi].item() < best_maxpair:
                    best_maxpair = fs[bi].item()
                    w_mp = (p[bi].numpy().copy(), mu[bi].numpy().copy())
print(f"\nALL {B} masks of n=3 with p1,p2,p3 >= 0.01:")
print(f"  MIN max(p1+p2, p1+p3, p2+p3) = {best_maxpair:.6f} | p = {np.round(w_mp[0], 5)}")
