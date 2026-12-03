import math, numpy as np, torch

torch.set_num_threads(4)

def h_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return -(xc * torch.log2(xc) + (1.0 - xc) * torch.log2(1.0 - xc))

def D_t(x):
    xc = torch.clamp(x, 1e-12, 1.0 - 1e-12)
    return xc * (1.0 - xc) * torch.log2((1.0 - xc) / xc)

def eval_thm34_torch(P, n):
    B = P.shape[0]
    cond_p = []; pref_p = []
    for k in range(n):
        m = 1 << k
        pr = P.view(B, 1 << (n - 1 - k), 2, m).sum(dim=1)
        p0 = pr[:, 0, :]; p1 = pr[:, 1, :]
        tot = p0 + p1; pref_p.append(tot)
        cond_p.append(p1 / torch.clamp(tot, min=1e-15))
    H = sum((pref_p[k] * h_t(cond_p[k])).sum(dim=1) for k in range(n))
    viol = torch.zeros(B, dtype=torch.float64)
    for k in range(n):
        m = 1 << k
        dk = (pref_p[k] * D_t(cond_p[k])).sum(dim=1)
        if k < n - 1:
            w_init = pref_p[k] * cond_p[k] * (1.0 - cond_p[k])
            J = torch.zeros((B, 2 * m, 2 * m), dtype=torch.float64)
            idx = torch.arange(m)
            J[:, idx, m + idx] = w_init; J[:, m + idx, idx] = w_init
            for i in range(k + 1, n):
                xi = cond_p[i].unsqueeze(2); yi = cond_p[i].unsqueeze(1)
                g = h_t(torch.maximum(xi, yi)) - 0.5 * (h_t(xi) + h_t(yi))
                dk = dk + (J * g).sum(dim=(1, 2))
                if i < n - 1:
                    p11 = torch.minimum(xi, yi); p00 = 1.0 - torch.maximum(xi, yi)
                    p10 = torch.relu(xi - yi); p01 = torch.relu(yi - xi)
                    J = torch.cat([torch.cat([J*p00, J*p01], dim=2), torch.cat([J*p10, J*p11], dim=2)], dim=1)
        viol = viol + torch.relu(dk)
    return H, viol

print("=== CHECK n=3, 4 PURE 1-PERM THM 34 WITH H > 0.005 (TINY ENTROPY ALLOWED!) ===", flush=True)
for n in [2, 3, 4]:
    M = 1 << n
    bits = torch.tensor([[(x >> b) & 1 for b in range(n)] for x in range(M)], dtype=torch.float64)
    torch.manual_seed(123)
    B = 256
    logits = (torch.randn((B, M), dtype=torch.float64) * 3.0).requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=0.06)
    best_p = 1.0; best_H = 0.0; best_P = None
    for step in range(800):
        opt.zero_grad()
        P = torch.softmax(logits, dim=1)
        p_max = (P @ bits).max(dim=1).values
        H, viol = eval_thm34_torch(P, n)
        loss = (p_max + 100.0 * viol + 5.0 * torch.relu(0.005 - H)).sum()
        loss.backward(); opt.step()
        if step % 200 == 199:
            with torch.no_grad():
                ok = (viol < 1e-6) & (H > 0.005)
                if ok.any():
                    cand = torch.where(ok, p_max, torch.full_like(p_max, 9.0))
                    bi = int(torch.argmin(cand).item())
                    if cand[bi].item() < best_p:
                        best_p = cand[bi].item(); best_H = H[bi].item(); best_P = P[bi].numpy().copy()
    print(f"  n={n} PURE 1-perm Thm34 (H>0.005): min p_max = {best_p:.6f} (H={best_H:.5f})", flush=True)
    if best_p < 0.499:
        print(f"    COUNTEREXAMPLE TO n={n} 1-perm PURE Thm34 >= 0.5!! P = {np.round(best_P, 4)}", flush=True)
