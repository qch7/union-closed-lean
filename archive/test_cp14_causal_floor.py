import math, itertools, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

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

print("=== PART 1: CHECK OPT & MIX CAUSAL LB ON ALL 113 3-BIT UC FAMILIES (ALL 6 PERMS!) ===", flush=True)
uc3 = []
for mask in range(1, 1 << 8):
    elems = [x for x in range(8) if (mask >> x) & 1]
    if len(elems) < 2: continue
    s = set(elems)
    if all((x | y) in s for x in elems for y in elems):
        uc3.append(elems)

max_opt_gap = -9.0; max_mix_gap = -9.0
for F in uc3:
    for pi in itertools.permutations(range(3)):
        v = np.zeros(8)
        for x in F:
            y = 0
            for k, bit in enumerate(pi):
                if (x >> bit) & 1: y |= (1 << k)
            v[y] = 1.0 / len(F)
        pt = torch.tensor(v, dtype=torch.float64).unsqueeze(0)
        H = math.log2(len(F))
        lb_opt = causal_chain_lb_torch(pt, 3, 0.0, 'opt').item()
        lb_mix = causal_chain_lb_torch(pt, 3, 0.5, 'mix').item()
        if lb_opt - H > max_opt_gap: max_opt_gap = lb_opt - H
        if lb_mix - H > max_mix_gap: max_mix_gap = lb_mix - H
print(f"  All 113 3-bit UC x 6 perms: max(lb_OPT - H) = {max_opt_gap:+.6f} | max(lb_mix0.5 - H) = {max_mix_gap:+.6f} (must be <= 0!)", flush=True)

print("\n=== PART 2: ADVERSARIAL PYTORCH SEARCH FOR MIN max_i p_i SUBJECT TO THEOREM 32 (CAUSAL CHAIN LB <= H) ===", flush=True)
def search_causal(n, specs, steps=600, B=96):
    N = 1 << n
    bits = torch.tensor([[(x >> b) & 1 for b in range(n)] for x in range(N)], dtype=torch.float64)
    torch.manual_seed(42)
    logits = (torch.randn((B, N), dtype=torch.float64) * 1.5).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.06)
    best_mp = 1.0; best_p = None
    for step in range(steps):
        opt.zero_grad()
        p = torch.softmax(logits, dim=1)
        H = -(p * torch.log2(torch.clamp(p, min=1e-15))).sum(dim=1)
        maxp = (p @ bits).max(dim=1).values
        viol = torch.zeros(B, dtype=torch.float64)
        for mode, th in specs:
            lb = causal_chain_lb_torch(p, n, th, mode)
            viol = viol + torch.relu(lb - H)
        loss = (maxp + 30.0 * viol + 5.0 * torch.relu(0.15 - H)).sum()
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
    mp_ind, _ = search_causal(n, [('mix', 0.0)], steps=500, B=64)
    mp_mix, _ = search_causal(n, [('mix', 0.0), ('mix', 0.5)], steps=500, B=64)
    mp_opt, p_opt = search_causal(n, [('opt', 0.0)], steps=500, B=64)
    mp_all, p_all = search_causal(n, [('mix', 0.0), ('mix', 0.5), ('mix', 0.9), ('opt', 0.0)], steps=500, B=64)
    print(f"  n={n}: Jaw1(th=0)={mp_ind:.6f} | +mix(0.5)={mp_mix:.6f} | OPT-only={mp_opt:.6f} | ALL={mp_all:.6f}", flush=True)
    if p_opt is not None:
        nz = np.where(p_opt > 0.01)[0]
        print(f"       OPT witness (n={n}): " + ", ".join(f"{x:0{n}b}:{p_opt[x]:.3f}" for x in nz), flush=True)
