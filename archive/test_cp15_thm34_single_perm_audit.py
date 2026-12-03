import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

def eval_single_perm_constraints(P, n, use_thm34=True, use_mix05=False, use_opt=False):
    # P: (B, 2^n)
    B = P.shape[0]
    # Compute cond_p[k] and pref_p[k] for k=0..n-1
    cond_p = []
    pref_p = []
    for k in range(n):
        m = 1 << k
        pr = P.view(B, 1 << (n - 1 - k), 2, m).sum(dim=1)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        tot = p0 + p1
        pref_p.append(tot)
        cond_p.append(p1 / torch.clamp(tot, min=1e-15))
    # H(P)
    H = sum((pref_p[k] * h_t(cond_p[k])).sum(dim=1) for k in range(n))
    viol = torch.zeros(B, dtype=torch.float64)

    # Jaw 1 (indep union chain-rule LB <= H)
    J_ind = torch.ones((B, 1, 1), dtype=torch.float64)
    lb_ind = torch.zeros(B, dtype=torch.float64)
    for k in range(n):
        x = cond_p[k].unsqueeze(2); y = cond_p[k].unsqueeze(1)
        lb_ind = lb_ind + (J_ind * h_t(x + y - x * y)).sum(dim=(1, 2))
        if k < n - 1:
            p00 = (1.0 - x) * (1.0 - y)
            p01 = (1.0 - x) * y
            p10 = x * (1.0 - y)
            p11 = x * y
            row0 = torch.cat([J_ind * p00, J_ind * p01], dim=2)
            row1 = torch.cat([J_ind * p10, J_ind * p11], dim=2)
            J_ind = torch.cat([row0, row1], dim=1)
    viol = viol + torch.relu(lb_ind - H)

    # Optional mix(0.5)
    if use_mix05:
        th = 0.5
        Jm = torch.ones((B, 1, 1), dtype=torch.float64)
        lbm = torch.zeros(B, dtype=torch.float64)
        for k in range(n):
            x = cond_p[k].unsqueeze(2); y = cond_p[k].unsqueeze(1)
            r = th * torch.maximum(x, y) + (1.0 - th) * (x + y - x * y)
            lbm = lbm + (Jm * h_t(r)).sum(dim=(1, 2))
            if k < n - 1:
                p11 = th * torch.minimum(x, y) + (1.0 - th) * (x * y)
                p00 = th * (1.0 - torch.maximum(x, y)) + (1.0 - th) * ((1.0 - x) * (1.0 - y))
                p10 = th * torch.relu(x - y) + (1.0 - th) * (x * (1.0 - y))
                p01 = th * torch.relu(y - x) + (1.0 - th) * ((1.0 - x) * y)
                row0 = torch.cat([Jm * p00, Jm * p01], dim=2)
                row1 = torch.cat([Jm * p10, Jm * p11], dim=2)
                Jm = torch.cat([row0, row1], dim=1)
        viol = viol + torch.relu(lbm - H)

    # Optional OPT
    if use_opt:
        Jo = torch.ones((B, 1, 1), dtype=torch.float64)
        lbo = torch.zeros(B, dtype=torch.float64)
        for k in range(n):
            x = cond_p[k].unsqueeze(2); y = cond_p[k].unsqueeze(1)
            r_lo = torch.maximum(x, y); r_hi = torch.clamp(x + y, max=1.0)
            r = torch.clamp(torch.full_like(x, 0.5), min=r_lo, max=r_hi)
            lbo = lbo + (Jo * h_t(r)).sum(dim=(1, 2))
            if k < n - 1:
                p00 = 1.0 - r; p11 = torch.relu(x + y - r); p10 = torch.relu(r - y); p01 = torch.relu(r - x)
                row0 = torch.cat([Jo * p00, Jo * p01], dim=2)
                row1 = torch.cat([Jo * p10, Jo * p11], dim=2)
                Jo = torch.cat([row0, row1], dim=1)
        viol = viol + torch.relu(lbo - H)

    # Theorem 34: Delta_k <= 0 for EVERY k = 0..n-1
    if use_thm34:
        for k in range(n):
            m = 1 << k
            dk = (pref_p[k] * D_t(cond_p[k])).sum(dim=1)
            if k < n - 1:
                w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])
                J = torch.zeros((B, 2 * m, 2 * m), dtype=torch.float64)
                idx = torch.arange(m)
                J[:, idx, m + idx] = w_init
                J[:, m + idx, idx] = w_init
                for i in range(k + 1, n):
                    xi = cond_p[i].unsqueeze(2); yi = cond_p[i].unsqueeze(1)
                    g = h_t(torch.maximum(xi, yi)) - 0.5 * (h_t(xi) + h_t(yi))
                    dk = dk + (J * g).sum(dim=(1, 2))
                    if i < n - 1:
                        p11 = torch.minimum(xi, yi)
                        p00 = 1.0 - torch.maximum(xi, yi)
                        p10 = torch.relu(xi - yi)
                        p01 = torch.relu(yi - xi)
                        row0 = torch.cat([J * p00, J * p01], dim=2)
                        row1 = torch.cat([J * p10, J * p11], dim=2)
                        J = torch.cat([row0, row1], dim=1)
            viol = viol + torch.relu(dk)
    return H, viol

print("=== PART 1: SINGLE-PERMUTATION ADVERSARIAL FLOOR ON GENERAL n-BIT DISTS (n=2,3,4,5) ===", flush=True)
for n in [2, 3, 4, 5]:
    M = 1 << n
    bits = torch.tensor([[(x >> b) & 1 for b in range(n)] for x in range(M)], dtype=torch.float64)
    for label, u34, u05, uopt in [
        ("Jaw1 + Thm34", True, False, False),
        ("Jaw1 + Thm34 + mix0.5", True, True, False),
        ("Jaw1 + Thm34 + mix0.5 + OPT", True, True, True),
    ]:
        torch.manual_seed(42)
        B = 96 if n <= 4 else 48
        steps = 600 if n <= 4 else 400
        logits = (torch.randn((B, M), dtype=torch.float64) * 2.0).requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.06)
        best_p = 1.0; best_H = 0.0
        for step in range(steps):
            opt.zero_grad()
            P = torch.softmax(logits, dim=1)
            p_max = (P @ bits).max(dim=1).values
            H, viol = eval_single_perm_constraints(P, n, use_thm34=u34, use_mix05=u05, use_opt=uopt)
            loss = (p_max + 80.0 * viol + 5.0 * torch.relu(0.15 - H)).sum()
            loss.backward(); opt.step()
            if step % 150 == 149 or step == steps - 1:
                with torch.no_grad():
                    ok = (viol < 1e-5) & (H > 0.15)
                    if ok.any():
                        cand = torch.where(ok, p_max, torch.full_like(p_max, 9.0))
                        bi = int(torch.argmin(cand).item())
                        if cand[bi].item() < best_p:
                            best_p = cand[bi].item(); best_H = H[bi].item()
        print(f"  n={n} | {label:28s}: min p_max = {best_p:.6f} (H={best_H:.4f})", flush=True)
